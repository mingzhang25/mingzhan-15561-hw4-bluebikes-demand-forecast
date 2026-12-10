"""Stage 2: build the model table (one row per station-hour) with features.

Forecasting setup: predict pickups for each hour of TOMORROW, the way a
rebalancing team would plan the night before. So every demand-history feature
is lagged by at least 24 hours: nothing from the same day is used.

Weather: we use observed hourly weather as a stand-in for a next-day weather
forecast. Real forecasts are less accurate, so results here are slightly
optimistic (stated as a limitation on the webpage).
"""
import json
import sys

import holidays
import numpy as np
import pandas as pd

from config import PROCESSED, RAW, START

WEATHER_VARS = ["temperature_2m", "precipitation", "rain", "snowfall", "wind_speed_10m"]


def load_weather():
    path = RAW / "weather_boston_hourly.json"
    if not path.exists():
        sys.exit(f"Missing {path}. Run python download_data.py first.")
    h = json.loads(path.read_text())["hourly"]
    w = pd.DataFrame({"hour": pd.to_datetime(h["time"]), **{v: h[v] for v in WEATHER_VARS}})
    # Daylight-saving transitions can produce a repeated local hour; keep one.
    w = w.drop_duplicates("hour").set_index("hour").sort_index()
    n_missing = int(w.isna().sum().sum())
    if n_missing:
        print(f"Weather: filling {n_missing} missing values by time interpolation")
        w = w.interpolate("time").ffill().bfill()
    return w.reset_index()


def main():
    src = PROCESSED / "hourly_counts.parquet"
    if not src.exists():
        sys.exit(f"Missing {src}. Run python src/step1_aggregate.py first.")
    df = pd.read_parquet(src).sort_values(["station_id", "hour"]).reset_index(drop=True)

    # --- calendar features
    df["hour_of_day"] = df["hour"].dt.hour
    df["day_of_week"] = df["hour"].dt.day_of_week
    us_ma = holidays.US(subdiv="MA", years=[2025, 2026])
    df["is_holiday"] = df["hour"].dt.date.map(lambda d: d in us_ma).astype(int)
    df["is_offday"] = ((df["day_of_week"] >= 5) | (df["is_holiday"] == 1)).astype(int)

    # --- weather
    df = df.merge(load_weather(), on="hour", how="left")
    assert df[WEATHER_VARS].notna().all().all(), "weather join left gaps"
    df["is_raining"] = (df["precipitation"] > 0.1).astype(int)

    # --- demand history (all lagged >= 24h; grid is complete so shift = hours)
    g = df.groupby("station_id")["pickups"]
    df["lag_24h"] = g.shift(24)
    df["lag_168h"] = g.shift(168)  # same hour, one week earlier
    # average of the same hour over the previous 7 days
    df["same_hour_mean_7d"] = sum(g.shift(24 * k) for k in range(1, 8)) / 7
    # total pickups at the station over the 24h ending 24h before this hour
    df["prev_day_total"] = g.transform(lambda s: s.shift(24).rolling(24).sum())

    # First 8 days lack a full week of history: drop them for every model so
    # all methods are scored on exactly the same rows.
    df = df[df["hour"] >= pd.Timestamp(START) + pd.Timedelta(days=8)].reset_index(drop=True)
    assert df[["lag_168h", "same_hour_mean_7d", "prev_day_total"]].notna().all().all()

    df.to_parquet(PROCESSED / "features.parquet", index=False)
    print(f"{len(df):,} rows, {df.shape[1]} columns, "
          f"{df['hour'].min()} to {df['hour'].max()}")
    print(df.describe().T[["mean", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
