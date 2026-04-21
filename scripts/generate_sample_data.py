from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_data(output_path: Path) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    start_date = pd.Timestamp("2023-01-01")
    end_date = pd.Timestamp("2024-12-31")
    dates = pd.date_range(start_date, end_date, freq="D")

    treated_cities = ["Metro_A", "Metro_B", "Metro_C", "Metro_D"]
    control_cities = ["Metro_E", "Metro_F", "Metro_G", "Metro_H"]
    all_cities = treated_cities + control_cities

    policy_start_date = pd.Timestamp("2024-01-15")

    rows = []
    for city in all_cities:
        treated = 1 if city in treated_cities else 0
        city_effect = rng.normal(0.0, 4.0)

        for dt in dates:
            day_of_year = dt.dayofyear
            month = dt.month
            seasonal_component = 7.0 * np.cos(2 * np.pi * (day_of_year / 365.25))

            temperature_c = 22 + 9 * np.sin(2 * np.pi * (day_of_year / 365.25)) + rng.normal(0, 2.0)
            humidity_pct = 60 + 15 * np.cos(2 * np.pi * (day_of_year / 365.25)) + rng.normal(0, 6.0)
            wind_mps = np.clip(rng.normal(3.4, 1.2), 0.2, None)
            rainfall_mm = np.clip(rng.gamma(1.2, 2.0) - 0.6, 0, None)

            policy_active = int(treated == 1 and dt >= policy_start_date)
            policy_effect = -6.0 if policy_active else 0.0

            industrial_shock = 0.0
            if month in [11, 12, 1]:
                industrial_shock = rng.normal(1.8, 1.3)

            pm25 = (
                45
                + city_effect
                + seasonal_component
                - 0.28 * temperature_c
                + 0.15 * humidity_pct
                - 1.35 * wind_mps
                + 0.35 * rainfall_mm
                + industrial_shock
                + policy_effect
                + rng.normal(0.0, 3.2)
            )
            pm25 = max(pm25, 5.0)

            rows.append(
                {
                    "date": dt,
                    "city": city,
                    "treated": treated,
                    "policy_active": policy_active,
                    "pm25": round(pm25, 3),
                    "temperature_c": round(temperature_c, 3),
                    "humidity_pct": round(humidity_pct, 3),
                    "wind_mps": round(wind_mps, 3),
                    "rainfall_mm": round(rainfall_mm, 3),
                }
            )

    df = pd.DataFrame(rows)
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["weekday"] = df["date"].dt.day_name()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[1]
    out_file = base_dir / "data" / "raw" / "air_quality_policy_data.csv"
    data = generate_sample_data(out_file)
    print(f"Sample dataset generated: {out_file}")
    print(f"Rows: {len(data):,}, Columns: {len(data.columns)}")
