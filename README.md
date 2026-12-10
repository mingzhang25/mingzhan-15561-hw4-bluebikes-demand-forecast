# Forecasting Bluebikes demand: can ML beat the lookup table?

Next-day, hourly forecasts of bike pickups at Boston's 50 busiest Bluebikes
stations. A LightGBM model is compared against two non-AI baselines and a
linear model on held-out months.

**Webpage with full write-up:** https://mingzhang25.github.io/mingzhan-15561-hw4-bluebikes-demand-forecast/

| Method (test: Oct–Nov 2026) | MAE | RMSE | R² |
|---|---|---|---|
| Historical average (non-AI) | 2.18 | 3.56 | 0.53 |
| Same hour last week (non-AI) | 2.62 | 4.20 | 0.35 |
| Ridge regression | 2.00 | 3.10 | 0.65 |
| **LightGBM** | **1.82** | **2.86** | **0.70** |

## Reproduce every number and figure

Requires Python 3.10+ (tested on 3.13, Windows 11). Total runtime is about 5–10 minutes,
mostly downloading.

```bash
pip install -r requirements.txt

python download_data.py          # 1. ~300 MB of trip data + hourly weather -> data/raw/
python src/step1_aggregate.py    # 2. trips -> hourly pickups per station (top 50)
python src/step2_features.py     # 3. add weather, holidays, lagged demand
python src/step3_train_eval.py   # 4. fit baselines + ridge + LightGBM; validation & test metrics
python src/step4_analysis.py     # 5. error breakdowns, bootstrap CI, figures for the webpage
python src/step5_weather_ablation.py  # 6. stress test: LightGBM retrained with no weather inputs
python -m unittest discover tests  # 7. tests for predict.py (input handling + consistency)
```

| Step | Produces | Shown on webpage as |
|---|---|---|
| 1 | `data/processed/hourly_counts.parquet`, `stations.csv` | Data section (50 stations, 31% of pickups) |
| 2 | `data/processed/features.parquet` | Model inputs |
| 3 | `results/metrics.json`, `test_predictions.parquet`, `lightgbm_model.txt`, `lightgbm_feature_importance.csv` | Results table |
| 4 | `results/error_breakdown.csv`, `station_errors.csv`, `worst_hours.csv`, `bootstrap.json`, `docs/figures/*.png` | All charts, "Where it still fails", confidence interval |
| 5 | `results/weather_ablation.csv` | "Stress test: what if the model doesn't know the weather?" table |

The processed data, trained model and results are committed, so you can skip
steps 1–5 and go straight to `predict.py` or the tests. Only the raw trip files (~1.1 GB unzipped) are left
out. `download_data.py` re-creates them. The LightGBM seed is fixed (`src/config.py`).

## Forecast one station-day (with input checking)

```bash
python src/predict.py --station M32006 --date 2026-11-15
python src/predict.py --station "Mass Ave / Amherst" --date 2026-12-01 --temp 3 --precip 0
```

Invalid input (unknown or ambiguous station, malformed date, date without
enough history, missing or implausible weather) exits with code 2 and a message
explaining what to fix. Missing pipeline files exit with code 3.

## Data sources

- Bluebikes trip history, Dec 2025 – Nov 2026: https://s3.amazonaws.com/hubway-data/index.html
  (linked from https://bluebikes.com/system-data)
- Hourly weather for Boston (42.36, −71.06): Open-Meteo historical API,
  https://open-meteo.com/en/docs/historical-weather-api
- US + Massachusetts holidays: Python `holidays` package

## Layout

```
download_data.py      fetch raw data
src/config.py         paths, date splits, settings
src/step1..4_*.py     pipeline stages
src/predict.py        command-line forecaster with input validation
tests/                unit tests
docs/                 webpage (GitHub Pages) + figures
data/processed/       station-hour tables (committed)
results/              metrics, predictions, trained model (committed)
```

## Evaluation design (short)

Chronological split: train Dec 2025–Aug 2026, validation Sep 2026 (early
stopping), test Oct–Nov 2026, scored once after refitting on train+validation.
All demand features are lagged ≥24 h (night-before forecasting). Observed
weather stands in for a weather forecast (a stated limitation).

Built for MIT 15.561 (Fall 2026), HW4, with Claude Code as the AI coding agent.
