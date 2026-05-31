#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent
import pandas as pd

DAYLIGHT_START = 7
DAY_STEPS = 13
RATIO_DENOM_FLOOR = 200.0


def sin_cos_encode(series: pd.Series | np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * np.asarray(series, dtype=np.float32) / period
    return np.sin(angle), np.cos(angle)


def diff_prev(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return np.concatenate([[0.0], np.diff(values)]).astype(np.float32)


def diff_day(values: np.ndarray, period: int = DAY_STEPS) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return np.concatenate(
        [np.zeros(period, dtype=np.float32), values[period:] - values[:-period]]
    ).astype(np.float32)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=np.float32))
    return series.rolling(window, min_periods=1).mean().to_numpy(np.float32)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    hour = df["time"].dt.hour.astype(np.int32)
    slot = (hour - DAYLIGHT_START).astype(np.int32)
    month = df["time"].dt.month.astype(np.int32)
    week = df["time"].dt.isocalendar().week.astype(np.int32)
    year_idx = (df["time"].dt.year - df["time"].dt.year.min()).astype(np.int32)
    time_trend = np.linspace(0.0, 1.0, len(df), dtype=np.float32)

    wid_map = {500: 0, 501: 1, 502: 2, 600: 3, 601: 4, 800: 5, 801: 6, 802: 7, 804: 8}
    weather_idx = df["weather_id"].map(wid_map).astype(np.int64)

    temp_c = (df["temp"].astype(np.float32) - 273.15).to_numpy()
    humidity = df["humidity"].astype(np.float32).to_numpy()
    pressure = df["pressure"].astype(np.float32).to_numpy()
    clouds_all = df["clouds_all"].astype(np.float32).to_numpy()
    wind_speed = df["wind_speed"].astype(np.float32).to_numpy()
    clear_sky = df["clear_sky"].astype(np.float32).to_numpy()
    avg_w = df["avg W"].astype(np.float32).to_numpy()

    hour_sin24, hour_cos24 = sin_cos_encode(hour, 24.0)
    slot_sin, slot_cos = sin_cos_encode(slot, float(DAY_STEPS))
    doy_sin, doy_cos = sin_cos_encode(df["day_of_year"], 365.25)
    month_sin, month_cos = sin_cos_encode(month, 12.0)
    week_sin, week_cos = sin_cos_encode(week, 52.18)
    wind_sin, wind_cos = sin_cos_encode(df["wind_deg"], 360.0)

    clear_sky_safe = np.clip(clear_sky, RATIO_DENOM_FLOOR, None)
    clear_cloud_adj = np.maximum(clear_sky * (1.0 - clouds_all / 100.0), 0.0)
    clear_util_ratio = np.clip(clear_cloud_adj / clear_sky_safe, 0.0, 1.2)
    power_ratio_hist = np.clip(avg_w / clear_sky_safe, 0.0, 1.5)
    power_gap_hist = avg_w - clear_sky
    cloud_attenuation = np.clip(1.0 - clouds_all / 100.0, 0.0, 1.0)

    clear_sky_log = np.log1p(clear_sky)
    clear_sky_sqrt = np.sqrt(clear_sky)

    clear_sky_diff_prev = diff_prev(clear_sky)
    clear_sky_diff_day = diff_day(clear_sky)
    clear_sky_accel = diff_prev(clear_sky_diff_prev)
    temp_diff_prev = diff_prev(temp_c)
    temp_diff_day = diff_day(temp_c)
    clouds_diff_prev = diff_prev(clouds_all)
    clouds_diff_day = diff_day(clouds_all)
    humidity_diff_prev = diff_prev(humidity)
    pressure_diff_prev = diff_prev(pressure)
    wind_speed_diff_prev = diff_prev(wind_speed)

    cloud_attenuation_mean_3 = rolling_mean(cloud_attenuation, 3)
    cloud_attenuation_mean_13 = rolling_mean(cloud_attenuation, 13)
    clear_util_ratio_mean_3 = np.clip(rolling_mean(clear_util_ratio, 3), 0.0, 1.2)
    clear_util_ratio_mean_13 = np.clip(rolling_mean(clear_util_ratio, 13), 0.0, 1.2)

    midday_slot = (DAY_STEPS - 1) / 2.0
    near_noon_flag = (np.abs(slot.to_numpy(np.float32) - midday_slot) <= 1.0).astype(np.float32)
    day_progress = np.clip(slot.to_numpy(np.float32) / float(max(DAY_STEPS - 1, 1)), 0.0, 1.0)

    return pd.DataFrame(
        {
            "temp": temp_c,
            "temp_diff_prev": temp_diff_prev,
            "temp_diff_day": temp_diff_day,
            "humidity": humidity,
            "humidity_diff_prev": humidity_diff_prev,
            "pressure": pressure,
            "pressure_diff_prev": pressure_diff_prev,
            "clouds_all": clouds_all,
            "clouds_diff_prev": clouds_diff_prev,
            "clouds_diff_day": clouds_diff_day,
            "wind_speed": wind_speed,
            "wind_speed_diff_prev": wind_speed_diff_prev,
            "clear_sky": clear_sky,
            "clear_sky_log": clear_sky_log,
            "clear_sky_sqrt": clear_sky_sqrt,
            "clear_cloud_adj": clear_cloud_adj,
            "clear_sky_diff_prev": clear_sky_diff_prev,
            "clear_sky_diff_day": clear_sky_diff_day,
            "clear_sky_accel": clear_sky_accel,
            "clear_util_ratio": clear_util_ratio,
            "clear_util_ratio_mean_3": clear_util_ratio_mean_3,
            "clear_util_ratio_mean_13": clear_util_ratio_mean_13,
            "cloud_attenuation": cloud_attenuation,
            "cloud_attenuation_mean_3": cloud_attenuation_mean_3,
            "cloud_attenuation_mean_13": cloud_attenuation_mean_13,
            "power_ratio_hist": power_ratio_hist,
            "power_gap_hist": power_gap_hist,
            "avg_W": avg_w,
            "weather_id": weather_idx,
            "hour_idx": hour.astype(np.int64),
            "slot_idx": slot.astype(np.int64),
            "month_idx": (month - 1).astype(np.int64),
            "year_idx_int": year_idx.astype(np.int64),
            "hour_sin24": hour_sin24,
            "hour_cos24": hour_cos24,
            "slot_sin": slot_sin,
            "slot_cos": slot_cos,
            "doy_sin": doy_sin,
            "doy_cos": doy_cos,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "week_sin": week_sin,
            "week_cos": week_cos,
            "wind_sin": wind_sin,
            "wind_cos": wind_cos,
            "year_idx": year_idx.astype(np.float32),
            "time_trend": time_trend,
            "day_progress": day_progress,
            "near_noon_flag": near_noon_flag,
            "low_clear_flag": (clear_sky < RATIO_DENOM_FLOOR).astype(np.float32),
            "is_day_start": (hour == DAYLIGHT_START).astype(np.float32),
            "is_day_end": (hour == DAYLIGHT_START + DAY_STEPS - 1).astype(np.float32),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        default=str(_PROJECT_ROOT / "energies-3058935-7to19.csv"),
    )
    parser.add_argument(
        "--output_path",
        default=str(_PROJECT_ROOT / "energies-3058935-processed-v2.csv"),
    )
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)

    df = pd.read_csv(input_path, parse_dates=["time"])
    result = build_features(df)
    result.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Done. Saved {len(result)} rows x {len(result.columns)} cols to: {output_path}")
    print(f"\nColumns: {list(result.columns)}")
    print(f"\n{result.head(5).to_string()}")


if __name__ == "__main__":
    main()
