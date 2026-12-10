"""Forecast tomorrow's hourly pickups at one station, with input checking.

Examples
  python src/predict.py --station M32006 --date 2026-11-15
  python src/predict.py --station "MIT at Mass Ave" --date 2026-12-01 --temp 4 --precip 0

The forecast for DATE uses only pickups up to the end of the previous day,
the same way the model was evaluated. Weather for DATE comes from the
downloaded observations if available, otherwise you must pass --temp and
--precip (e.g. from a weather forecast).

Exit codes: 0 = success, 2 = invalid input (message explains what to fix),
3 = required project files missing (message says which step to run).
"""
import argparse
import difflib
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import PROCESSED, RAW, RESULTS, VALID_END

FEATURES = ["station_id", "hour_of_day", "day_of_week", "temperature_2m", "precipitation",
            "snowfall", "wind_speed_10m", "is_raining", "is_holiday", "is_offday", "lag_24h",
            "lag_168h", "same_hour_mean_7d", "prev_day_total"]
TEMP_RANGE = (-40.0, 50.0)     # °C, plausible for Boston with margin
PRECIP_RANGE = (0.0, 100.0)    # mm/hour


class InputError(ValueError):
    """Bad user input: shown to the user, exit code 2."""


class MissingFiles(RuntimeError):
    """Pipeline outputs not found: exit code 3."""


def load_assets():
    need = {"model": RESULTS / "lightgbm_model.txt",
            "counts": PROCESSED / "hourly_counts.parquet",
            "features": PROCESSED / "features.parquet",
            "stations": PROCESSED / "stations.csv",
            "weather": RAW / "weather_boston_hourly.json"}
    missing = [str(p) for p in need.values() if not p.exists()]
    if missing:
        raise MissingFiles("Missing files:\n  " + "\n  ".join(missing) +
                           "\nRun download_data.py and src/step1..step3 first (see README).")
    model = lgb.Booster(model_file=str(need["model"]))
    counts = pd.read_parquet(need["counts"])
    feats = pd.read_parquet(need["features"], columns=["station_id", "hour", "day_of_week",
                                                       "hour_of_day", "pickups"])
    stations = pd.read_csv(need["stations"])
    h = json.loads(need["weather"].read_text())["hourly"]
    weather = pd.DataFrame({"hour": pd.to_datetime(h["time"]),
                            **{k: h[k] for k in ["temperature_2m", "precipitation",
                                                 "snowfall", "wind_speed_10m"]}})
    weather = weather.drop_duplicates("hour")
    return model, counts, feats, stations, weather


def resolve_station(text, stations):
    """Accept an exact station ID or (part of) a station name."""
    if not isinstance(text, str) or not text.strip():
        raise InputError("Station is empty. Pass a station ID like M32006 or part of a name.")
    t = text.strip()
    ids = stations["station_id"].astype(str)
    if t.upper() in set(ids.str.upper()):
        return stations[ids.str.upper() == t.upper()].iloc[0]
    hits = stations[stations["name"].str.contains(t, case=False, regex=False)]
    if len(hits) == 1:
        return hits.iloc[0]
    if len(hits) > 1:
        opts = "; ".join(f"{r.station_id} ({r.name})" for r in hits.itertuples())
        raise InputError(f"'{t}' matches {len(hits)} stations: {opts}. Be more specific.")
    close = difflib.get_close_matches(t, list(stations["name"]) + list(ids), n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise InputError(f"Unknown station '{t}'. The model covers only the "
                     f"{len(stations)} busiest stations (see data/processed/stations.csv).{hint}")


def parse_date(text, first_ok, last_ok):
    try:
        d = pd.Timestamp(pd.to_datetime(text, format="%Y-%m-%d"))
    except (ValueError, TypeError):
        raise InputError(f"Date '{text}' is not in YYYY-MM-DD format.") from None
    if not first_ok <= d <= last_ok:
        raise InputError(f"Date {d.date()} is outside the supported range "
                         f"{first_ok.date()} to {last_ok.date()}: the forecast needs the "
                         "7 previous days of observed pickups.")
    return d


def check_range(name, value, lo, hi):
    if value is None:
        return None
    if not np.isfinite(value) or not lo <= value <= hi:
        raise InputError(f"{name}={value} is outside the plausible range [{lo}, {hi}].")
    return float(value)


def build_rows(station_id, day, counts, weather, temp=None, precip=None):
    s = counts[counts["station_id"] == station_id].set_index("hour")["pickups"]
    hours = pd.date_range(day, periods=24, freq="h")
    get = lambda ts: s.get(ts, np.nan)  # noqa: E731
    rows = pd.DataFrame({
        "station_id": station_id, "hour": hours, "hour_of_day": hours.hour,
        "day_of_week": hours.day_of_week,
        "lag_24h": [get(t - pd.Timedelta(hours=24)) for t in hours],
        "lag_168h": [get(t - pd.Timedelta(hours=168)) for t in hours],
        "same_hour_mean_7d": [np.mean([get(t - pd.Timedelta(hours=24 * k)) for k in range(1, 8)])
                              for t in hours],
        "prev_day_total": [sum(get(t - pd.Timedelta(hours=k)) for k in range(24, 48))
                           for t in hours],
    })
    if rows[["lag_24h", "lag_168h", "same_hour_mean_7d", "prev_day_total"]].isna().any().any():
        raise InputError(f"Not enough pickup history before {day.date()} for this station.")

    import holidays
    rows["is_holiday"] = int(day.date() in holidays.US(subdiv="MA", years=[day.year]))
    rows["is_offday"] = int(day.day_of_week >= 5 or rows["is_holiday"].iat[0] == 1)

    w = weather.set_index("hour").reindex(hours)
    weather_source = "observed"
    if temp is not None or precip is not None or w.isna().any().any():
        if temp is None or precip is None:
            raise InputError(f"No weather on file for {day.date()}: pass both --temp (°C) and "
                             "--precip (mm/hour), e.g. from a weather forecast.")
        w = pd.DataFrame({"temperature_2m": temp, "precipitation": precip,
                          "snowfall": 0.0, "wind_speed_10m": weather["wind_speed_10m"].median()},
                         index=hours)
        weather_source = "user-supplied (flat for all 24 hours)"
    for c in ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m"]:
        rows[c] = w[c].to_numpy()
    rows["is_raining"] = (rows["precipitation"] > 0.1).astype(int)
    return rows, weather_source


def forecast(station, date, temp=None, precip=None, assets=None):
    model, counts, feats, stations, weather = assets or load_assets()
    st = resolve_station(station, stations)
    first_ok = counts["hour"].min().normalize() + pd.Timedelta(days=8)
    last_ok = counts["hour"].max().normalize() + pd.Timedelta(days=1)
    day = parse_date(date, first_ok, last_ok)
    temp = check_range("temp", temp, *TEMP_RANGE)
    precip = check_range("precip", precip, *PRECIP_RANGE)

    rows, source = build_rows(st["station_id"], day, counts, weather, temp, precip)
    X = rows[FEATURES].copy()
    X["station_id"] = pd.Categorical(X["station_id"], categories=sorted(stations["station_id"]))
    rows["forecast"] = np.clip(model.predict(X), 0, None)

    # Non-AI comparison: historical average from the same period the model saw.
    seen = feats[feats["hour"] <= VALID_END]
    hist = (seen[seen["station_id"] == st["station_id"]]
            .groupby(["day_of_week", "hour_of_day"])["pickups"].mean())
    rows["historical_avg"] = [hist.get((d, h), 0.0) for d, h in
                              zip(rows["day_of_week"], rows["hour_of_day"])]
    actual = counts[(counts["station_id"] == st["station_id"]) & counts["hour"].isin(rows["hour"])]
    rows = rows.merge(actual[["hour", "pickups"]].rename(columns={"pickups": "actual"}),
                      on="hour", how="left")
    notes = [f"Weather: {source}."]
    if day <= pd.Timestamp(VALID_END):
        notes.append("This date was in the model's training data, so accuracy here is "
                     "optimistic. Use Oct-Nov 2026 dates for honest out-of-sample checks.")
    return st, rows, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--station", required=True, help="station ID (e.g. M32006) or part of its name")
    ap.add_argument("--date", required=True, help="day to forecast, YYYY-MM-DD")
    ap.add_argument("--temp", type=float, help="temperature °C (required if no weather on file)")
    ap.add_argument("--precip", type=float, help="precipitation mm/hour (required if no weather on file)")
    a = ap.parse_args(argv)
    try:
        st, rows, notes = forecast(a.station, a.date, a.temp, a.precip)
    except InputError as e:
        print(f"Input error: {e}", file=sys.stderr)
        return 2
    except MissingFiles as e:
        print(f"Setup error: {e}", file=sys.stderr)
        return 3
    print(f"Hourly pickup forecast for {st['name']} ({st['station_id']}) on {a.date}")
    out = rows[["hour_of_day", "forecast", "historical_avg", "actual"]].copy()
    out.columns = ["hour", "LightGBM", "hist_avg", "actual"]
    print(out.round(1).to_string(index=False, na_rep="-"))
    print(f"Day total: LightGBM {out['LightGBM'].sum():.0f}, historical avg "
          f"{out['hist_avg'].sum():.0f}" +
          (f", actual {out['actual'].sum():.0f}" if out["actual"].notna().all() else ""))
    for n in notes:
        print("Note:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
