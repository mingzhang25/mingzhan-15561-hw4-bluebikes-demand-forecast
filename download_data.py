"""Download raw data for the Bluebikes demand-forecasting project.

Sources
- Bluebikes trip history: https://s3.amazonaws.com/hubway-data/index.html
  (linked from https://bluebikes.com/system-data)
- Hourly Boston weather: Open-Meteo historical archive API (no key needed)
  https://open-meteo.com/en/docs/historical-weather-api

Usage:  python download_data.py
Files are saved to data/raw/ (trip files are unzipped to CSV). Re-running skips
files that already exist.
"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
BUCKET = "https://s3.amazonaws.com/hubway-data/"

# 12 most recent months available as of Dec 2026 (Dec 2025 - Nov 2026).
# Note: Sep 2026 is published as a plain CSV, not a zip.
TRIP_FILES = [
    "202512-bluebikes-tripdata.zip",
    "202601-bluebikes-tripdata.zip",
    "202602-bluebikes-tripdata.zip",
    "202603-bluebikes-tripdata.zip",
    "202604-bluebikes-tripdata.zip",
    "202605-bluebikes-tripdata.zip",
    "202606-bluebikes-tripdata.zip",
    "202607-bluebikes-tripdata.zip",
    "202608-bluebikes-tripdata.zip",
    "202609-bluebikes-tripdata.csv",
    "202610-bluebikes-tripdata.zip",
    "202611-bluebikes-tripdata.zip",
]

WEATHER_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude=42.36&longitude=-71.06"
    "&start_date=2025-12-01&end_date=2026-11-30"
    "&hourly=temperature_2m,precipitation,rain,snowfall,wind_speed_10m"
    "&timezone=America/New_York"
)


def fetch(url: str, dest: Path) -> None:
    print(f"Downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    failures = []

    for name in TRIP_FILES:
        month = name[:6]
        csv_path = RAW / f"{month}-bluebikes-tripdata.csv"
        if csv_path.exists():
            print(f"Already have {csv_path.name}")
            continue
        try:
            if name.endswith(".csv"):
                fetch(BUCKET + name, csv_path)
                continue
            zip_path = RAW / name
            fetch(BUCKET + name, zip_path)
            with zipfile.ZipFile(zip_path) as z:
                # Zips contain one CSV, sometimes alongside __MACOSX junk.
                members = [m for m in z.namelist()
                           if m.lower().endswith(".csv") and "__MACOSX" not in m]
                if len(members) != 1:
                    raise ValueError(f"expected 1 CSV in {name}, found {members}")
                with z.open(members[0]) as src, open(csv_path, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
            zip_path.unlink()
        except Exception as e:  # keep going; report at end
            print(f"  FAILED {name}: {e}")
            failures.append(name)

    weather_path = RAW / "weather_boston_hourly.json"
    if weather_path.exists():
        print(f"Already have {weather_path.name}")
    else:
        try:
            fetch(WEATHER_URL, weather_path)
            data = json.loads(weather_path.read_text())
            if "hourly" not in data:
                raise ValueError(f"unexpected response: {str(data)[:200]}")
        except Exception as e:
            print(f"  FAILED weather: {e}")
            weather_path.unlink(missing_ok=True)
            failures.append("weather")

    if failures:
        print(f"\n{len(failures)} download(s) failed: {failures}. Re-run to retry.")
        return 1
    print("\nAll data downloaded to", RAW)
    return 0


if __name__ == "__main__":
    sys.exit(main())
