"""Stage 1: turn ~4.7M raw trips into hourly pickup counts per station.

Output: data/processed/hourly_counts.parquet with one row per
(station_id, hour) for the top-N stations, including hours with 0 pickups.
"""
import sys

import pandas as pd

from config import END, N_STATIONS, PROCESSED, RAW, START, TRAIN_END

COLS = ["started_at", "start_station_id", "start_station_name", "start_lat", "start_lng"]


def load_month(path):
    df = pd.read_csv(path, usecols=COLS, dtype={"start_station_id": "string",
                                                 "start_station_name": "string"})
    n0 = len(df)
    df["started_at"] = pd.to_datetime(df["started_at"], format="ISO8601", errors="coerce")
    # Drop trips we cannot attribute: unparseable time or no start station
    # (e.g. e-bikes picked up away from a dock).
    df = df.dropna(subset=["started_at", "start_station_id"])
    df["start_station_id"] = df["start_station_id"].str.strip()
    df = df[df["start_station_id"] != ""]
    print(f"  {path.name}: {n0:,} trips, kept {len(df):,} ({n0 - len(df):,} dropped)")
    return df


def main():
    files = sorted(RAW.glob("*-bluebikes-tripdata.csv"))
    if len(files) != 12:
        sys.exit(f"Expected 12 monthly trip files in {RAW}, found {len(files)}. "
                 "Run python download_data.py first.")
    PROCESSED.mkdir(parents=True, exist_ok=True)

    parts, stations = [], []
    for f in files:
        df = load_month(f)
        df["hour"] = df["started_at"].dt.floor("h")
        parts.append(df.groupby(["start_station_id", "hour"]).size().rename("pickups"))
        stations.append(df[["start_station_id", "start_station_name", "start_lat", "start_lng"]])

    counts = pd.concat(parts).groupby(level=[0, 1]).sum().reset_index()
    counts = counts.rename(columns={"start_station_id": "station_id"})
    counts = counts[(counts["hour"] >= START) & (counts["hour"] <= END)]

    # Pick stations using the TRAINING period only, so the choice of
    # stations does not peek at test months.
    train_totals = (counts[counts["hour"] <= TRAIN_END]
                    .groupby("station_id")["pickups"].sum()
                    .sort_values(ascending=False))
    top = train_totals.head(N_STATIONS).index

    # Station metadata: most common name, median coordinates.
    meta = pd.concat(stations)
    meta = meta[meta["start_station_id"].isin(top)]
    meta = (meta.groupby("start_station_id")
            .agg(name=("start_station_name", lambda s: s.mode().iat[0]),
                 lat=("start_lat", "median"), lng=("start_lng", "median"))
            .reset_index().rename(columns={"start_station_id": "station_id"}))
    meta["train_pickups"] = meta["station_id"].map(train_totals)
    meta = meta.sort_values("train_pickups", ascending=False)
    meta.to_csv(PROCESSED / "stations.csv", index=False)

    # Full station x hour grid so hours with zero pickups are explicit.
    hours = pd.date_range(START, END, freq="h")
    grid = pd.MultiIndex.from_product([top, hours], names=["station_id", "hour"]).to_frame(index=False)
    out = grid.merge(counts, on=["station_id", "hour"], how="left")
    out["pickups"] = out["pickups"].fillna(0).astype("int32")
    out.to_parquet(PROCESSED / "hourly_counts.parquet", index=False)

    share = out["pickups"].sum() / counts["pickups"].sum()
    print(f"\n{len(top)} stations x {len(hours):,} hours = {len(out):,} rows")
    print(f"These stations account for {share:.1%} of all docked pickups")
    print(f"Zero-pickup hours: {(out['pickups'] == 0).mean():.1%}")
    print(meta.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
