"""Stage 5: how much does the result depend on knowing the actual weather?

The main model is given the weather that actually happened, but a planner the
night before only has a forecast. This retrains LightGBM with NO weather inputs
(same protocol as stage 3) as a worst-case bound: a real forecast sits between
"no weather" and "perfect weather".

Writes results/weather_ablation.csv and prints the comparison.
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import PROCESSED, RESULTS, TRAIN_END, VALID_END
from step3_train_eval import LGB_FEATURES, LGB_PARAMS, lgb_frame

WEATHER = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "is_raining"]
NO_WEATHER = [f for f in LGB_FEATURES if f not in WEATHER]


def frame(df, cats):
    return lgb_frame(df, cats)[NO_WEATHER]


def main():
    feats, preds_path = PROCESSED / "features.parquet", RESULTS / "test_predictions.parquet"
    if not (feats.exists() and preds_path.exists()):
        sys.exit("Run src/step1..step3 first.")
    df = pd.read_parquet(feats)
    train = df[df["hour"] <= TRAIN_END]
    valid = df[(df["hour"] > TRAIN_END) & (df["hour"] <= VALID_END)]
    trval = df[df["hour"] <= VALID_END]
    test = df[df["hour"] > VALID_END]
    cats = sorted(df["station_id"].unique())

    m = lgb.LGBMRegressor(n_estimators=3000, **LGB_PARAMS)
    m.fit(frame(train, cats), train["pickups"],
          eval_X=(frame(valid, cats),), eval_y=(valid["pickups"],), eval_metric="l1",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    final = lgb.LGBMRegressor(n_estimators=m.best_iteration_, **LGB_PARAMS)
    final.fit(frame(trval, cats), trval["pickups"])

    p = pd.read_parquet(preds_path)  # same row order as test (stage 3)
    assert (p["hour"].to_numpy() == test["hour"].to_numpy()).all()
    p["lightgbm_no_weather"] = final.predict(frame(test, cats))

    conds = {"All test hours": np.ones(len(p), bool),
             "Dry hours": p["is_raining"] == 0,
             "Rain (>0.1 mm/h)": p["is_raining"] == 1,
             "Heavy rain (>2 mm/h)": p["precipitation"] > 2,
             "Holidays": p["is_holiday"] == 1,
             "Rush hours": p["hour_of_day"].isin([7, 8, 9, 16, 17, 18, 19])}
    rows = []
    for name, mask in conds.items():
        s = p[mask]
        mae = {k: (s["pickups"] - s[k]).abs().mean()
               for k in ["baseline_hist_avg", "lightgbm", "lightgbm_no_weather"]}
        rows.append({"condition": name, "hours": int(mask.sum()),
                     "mae_hist_avg": mae["baseline_hist_avg"],
                     "mae_lgbm_with_weather": mae["lightgbm"],
                     "mae_lgbm_no_weather": mae["lightgbm_no_weather"],
                     "gain_with_weather_pct": 100 * (1 - mae["lightgbm"] / mae["baseline_hist_avg"]),
                     "gain_no_weather_pct": 100 * (1 - mae["lightgbm_no_weather"] / mae["baseline_hist_avg"])})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(RESULTS / "weather_ablation.csv", index=False)
    y = p["pickups"]
    r2 = 1 - ((y - p["lightgbm_no_weather"]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"No-weather LightGBM: rounds {m.best_iteration_}, test R2 {r2:.3f}, "
          f"RMSE {np.sqrt(((y - p['lightgbm_no_weather']) ** 2).mean()):.3f}")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
