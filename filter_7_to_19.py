#!/usr/bin/env python3
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    input_path = _PROJECT_ROOT / "energies-3058935-supplementary.xlsx"
    output_path = _PROJECT_ROOT / "energies-3058935-7to19.csv"
    sheet_name = "pv-forecast-openmeteo-2020-2022"

    df = pd.read_excel(input_path, sheet_name=sheet_name)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])

    # Keep records from 07:00 to 19:00 (inclusive) for every day.
    filtered_df = df[(df["time"].dt.hour >= 7) & (df["time"].dt.hour <= 19)]

    filtered_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Done. Saved {len(filtered_df)} rows to: {output_path}")


if __name__ == "__main__":
    main()
