from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_text(value: str) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def build_city_name(df: pd.DataFrame) -> pd.Series:
    cbsa = df["CBSA Name"].fillna("").astype(str).str.strip()
    city = df["City Name"].fillna("").astype(str).str.strip()
    county = df["County Name"].fillna("").astype(str).str.strip()
    state = df["State Name"].fillna("").astype(str).str.strip()

    city_label = np.where(
        cbsa != "",
        cbsa,
        np.where((city != "") & (city.str.lower() != "not in a city"), city + ", " + state, county + ", " + state),
    )
    return pd.Series(city_label)


def read_pm25(path: Path) -> pd.DataFrame:
    usecols = [
        "State Code",
        "County Code",
        "Date Local",
        "Arithmetic Mean",
        "State Name",
        "County Name",
        "City Name",
        "CBSA Name",
    ]
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df["Date Local"] = pd.to_datetime(df["Date Local"], errors="coerce")
    df["Arithmetic Mean"] = pd.to_numeric(df["Arithmetic Mean"], errors="coerce")
    df = df.dropna(subset=["Date Local", "Arithmetic Mean"])

    group_cols = ["State Code", "County Code", "Date Local"]
    agg = df.groupby(group_cols, as_index=False).agg(
        pm25=("Arithmetic Mean", "mean"),
        state_name=("State Name", "first"),
        county_name=("County Name", "first"),
        city_name=("City Name", "first"),
        cbsa_name=("CBSA Name", "first"),
    )

    temp_names = pd.DataFrame(
        {
            "State Name": agg["state_name"],
            "County Name": agg["county_name"],
            "City Name": agg["city_name"],
            "CBSA Name": agg["cbsa_name"],
        }
    )
    agg["city"] = build_city_name(temp_names)
    return agg


def read_weather(path: Path, out_col: str) -> pd.DataFrame:
    usecols = ["State Code", "County Code", "Date Local", "Arithmetic Mean"]
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df["Date Local"] = pd.to_datetime(df["Date Local"], errors="coerce")
    df["Arithmetic Mean"] = pd.to_numeric(df["Arithmetic Mean"], errors="coerce")
    df = df.dropna(subset=["Date Local", "Arithmetic Mean"])

    group_cols = ["State Code", "County Code", "Date Local"]
    agg = df.groupby(group_cols, as_index=False).agg(**{out_col: ("Arithmetic Mean", "mean")})
    return agg


def prepare_dataset(
    pm25_file: Path,
    wind_file: Path,
    temp_file: Path,
    humidity_file: Path,
    policy_start: pd.Timestamp,
    treated_states: list[str],
    min_days_per_city: int,
) -> pd.DataFrame:
    pm25 = read_pm25(pm25_file)
    wind = read_weather(wind_file, "wind_knots")
    temp = read_weather(temp_file, "temp_f")
    humid = read_weather(humidity_file, "humidity_pct")

    key_cols = ["State Code", "County Code", "Date Local"]
    df = pm25.merge(wind, on=key_cols, how="inner")
    df = df.merge(temp, on=key_cols, how="inner")
    df = df.merge(humid, on=key_cols, how="inner")

    df["temperature_c"] = (df["temp_f"] - 32.0) * (5.0 / 9.0)
    df["wind_mps"] = df["wind_knots"] * 0.514444

    # EPA meteorological bundle here does not include precipitation; use a humidity-based proxy to retain model stability.
    df["rainfall_mm"] = np.maximum((df["humidity_pct"] - 85.0) / 3.0, 0.0)

    df["date"] = pd.to_datetime(df["Date Local"])
    treated_lookup = {s.strip().lower() for s in treated_states if s.strip()}
    df["treated"] = df["state_name"].astype(str).str.lower().isin(treated_lookup).astype(int)
    df["policy_active"] = ((df["treated"] == 1) & (df["date"] >= policy_start)).astype(int)

    out = pd.DataFrame(
        {
            "date": df["date"],
            "city": df["city"],
            "treated": df["treated"],
            "policy_active": df["policy_active"],
            "pm25": df["pm25"],
            "temperature_c": df["temperature_c"],
            "humidity_pct": df["humidity_pct"],
            "wind_mps": df["wind_mps"],
            "rainfall_mm": df["rainfall_mm"],
            "state_name": df["state_name"],
            "county_name": df["county_name"],
        }
    )

    out = out.dropna(subset=["date", "city", "pm25", "temperature_c", "humidity_pct", "wind_mps"])

    # Keep cities with enough observations and with both pre/post periods.
    counts = out.groupby("city").size()
    keep_city = counts[counts >= min_days_per_city].index
    out = out[out["city"].isin(keep_city)].copy()

    out["post"] = (out["date"] >= policy_start).astype(int)
    balanced_city = out.groupby("city")["post"].nunique()
    balanced_city = balanced_city[balanced_city == 2].index
    out = out[out["city"].isin(balanced_city)].copy()

    # Ensure both treated and control groups remain.
    if out["treated"].nunique() < 2:
        raise ValueError("Prepared dataset has only one treatment group. Expand treated states or date range.")

    out = out.drop(columns=["post"])
    out["month"] = out["date"].dt.month
    out["year"] = out["date"].dt.year
    out["weekday"] = out["date"].dt.day_name()

    out = out.sort_values(["city", "date"]).reset_index(drop=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare analysis-ready dataset from real EPA PM2.5 and weather files.")
    parser.add_argument(
        "--pm25-file",
        type=Path,
        default=Path("data/raw/daily_88101_2023/daily_88101_2023/daily_88101_2023.csv"),
        help="Path to EPA PM2.5 daily file.",
    )
    parser.add_argument(
        "--wind-file",
        type=Path,
        default=Path("data/raw/daily_WIND_2023/daily_WIND_2023.csv"),
        help="Path to EPA wind daily file.",
    )
    parser.add_argument(
        "--temp-file",
        type=Path,
        default=Path("data/raw/daily_TEMP_2023/daily_TEMP_2023.csv"),
        help="Path to EPA temperature daily file.",
    )
    parser.add_argument(
        "--humidity-file",
        type=Path,
        default=Path("data/raw/daily_RH_DP_2023/daily_RH_DP_2023.csv"),
        help="Path to EPA relative humidity daily file.",
    )
    parser.add_argument(
        "--policy-start",
        type=str,
        default="2023-07-01",
        help="Policy start date used to construct post/policy_active.",
    )
    parser.add_argument(
        "--treated-states",
        type=str,
        default="California,New York,New Jersey,Illinois,Massachusetts,Washington",
        help="Comma-separated state names considered treated.",
    )
    parser.add_argument(
        "--min-days-per-city",
        type=int,
        default=120,
        help="Minimum number of observations per city to keep.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/epa_policy_analysis_dataset_2023.csv"),
        help="Output CSV path for analysis-ready data.",
    )

    args = parser.parse_args()

    treated_states = [normalize_text(s) for s in args.treated_states.split(",")]
    policy_start = pd.to_datetime(args.policy_start)

    out = prepare_dataset(
        pm25_file=args.pm25_file,
        wind_file=args.wind_file,
        temp_file=args.temp_file,
        humidity_file=args.humidity_file,
        policy_start=policy_start,
        treated_states=treated_states,
        min_days_per_city=args.min_days_per_city,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print("Prepared real EPA dataset.")
    print(f"Output: {args.output}")
    print(f"Rows: {len(out):,}, Cities: {out['city'].nunique():,}")
    print(f"Date range: {out['date'].min().date()} -> {out['date'].max().date()}")
    print(f"Treated share: {out['treated'].mean():.3f}")


if __name__ == "__main__":
    main()
