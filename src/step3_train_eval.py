"""Stage 3: fit two non-AI baselines and two ML models; score on held-out months.

Protocol
1. Fit on train (Dec-Aug), tune/early-stop on validation (Sep).
2. Refit every method on train+validation, then score ONCE on test (Oct-Nov).

Methods
- baseline_hist_avg  : average pickups for this station, day-of-week and hour
                       (the "look it up in last year's table" approach)
- baseline_last_week : same station, same hour, one week earlier
- ridge              : linear regression (L2) on one-hot station / hour x day-type,
                       weather and lagged demand
- lightgbm           : gradient-boosted trees, Poisson loss, same features
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import PROCESSED, RESULTS, SEED, TRAIN_END, VALID_END

NUMERIC = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "is_raining",
           "is_holiday", "is_offday", "lag_24h", "lag_168h", "same_hour_mean_7d",
           "prev_day_total"]
LGB_FEATURES = ["station_id", "hour_of_day", "day_of_week"] + NUMERIC


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


# ---------------- baselines
def fit_hist_avg(train):
    return train.groupby(["station_id", "day_of_week", "hour_of_day"])["pickups"].mean()


def predict_hist_avg(table, df):
    key = pd.MultiIndex.from_frame(df[["station_id", "day_of_week", "hour_of_day"]])
    return table.reindex(key).fillna(0).to_numpy()


# ---------------- ridge
def make_ridge():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["station_id", "hour_x_daytype"]),
        ("num", StandardScaler(), NUMERIC),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0))


def ridge_frame(df):
    out = df[["station_id"] + NUMERIC].copy()
    out["hour_x_daytype"] = df["hour_of_day"].astype(str) + "_" + df["is_offday"].astype(str)
    return out


# ---------------- lightgbm
def lgb_frame(df, categories):
    X = df[LGB_FEATURES].copy()
    X["station_id"] = pd.Categorical(X["station_id"], categories=categories)
    return X


LGB_PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=63,
                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, random_state=SEED, verbose=-1)


def main():
    src = PROCESSED / "features.parquet"
    if not src.exists():
        sys.exit(f"Missing {src}. Run python src/step2_features.py first.")
    df = pd.read_parquet(src)
    RESULTS.mkdir(parents=True, exist_ok=True)

    train = df[df["hour"] <= TRAIN_END]
    valid = df[(df["hour"] > TRAIN_END) & (df["hour"] <= VALID_END)]
    test = df[df["hour"] > VALID_END]
    trval = df[df["hour"] <= VALID_END]
    print(f"train {len(train):,}  valid {len(valid):,}  test {len(test):,} rows")
    cats = sorted(df["station_id"].unique())

    # ---- step 1: validation (choose LightGBM rounds; sanity-check all methods)
    val_scores = {}
    val_scores["baseline_hist_avg"] = metrics(valid["pickups"], predict_hist_avg(fit_hist_avg(train), valid))
    val_scores["baseline_last_week"] = metrics(valid["pickups"], valid["lag_168h"])
    ridge = make_ridge().fit(ridge_frame(train), train["pickups"])
    val_scores["ridge"] = metrics(valid["pickups"], np.clip(ridge.predict(ridge_frame(valid)), 0, None))

    booster = lgb.LGBMRegressor(n_estimators=3000, **LGB_PARAMS)
    booster.fit(lgb_frame(train, cats), train["pickups"],
                eval_X=(lgb_frame(valid, cats),), eval_y=(valid["pickups"],), eval_metric="l1",
                callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iter = booster.best_iteration_
    val_scores["lightgbm"] = metrics(valid["pickups"], booster.predict(lgb_frame(valid, cats)))
    print(f"LightGBM best iteration on validation: {best_iter}")

    # ---- step 2: refit on train+valid, score once on test
    preds = test[["station_id", "hour", "hour_of_day", "day_of_week", "is_offday",
                  "is_holiday", "is_raining", "precipitation", "temperature_2m",
                  "pickups"]].copy()
    preds["baseline_hist_avg"] = predict_hist_avg(fit_hist_avg(trval), test)
    preds["baseline_last_week"] = test["lag_168h"].to_numpy()
    ridge = make_ridge().fit(ridge_frame(trval), trval["pickups"])
    preds["ridge"] = np.clip(ridge.predict(ridge_frame(test)), 0, None)
    final = lgb.LGBMRegressor(n_estimators=best_iter, **LGB_PARAMS)
    final.fit(lgb_frame(trval, cats), trval["pickups"])
    preds["lightgbm"] = final.predict(lgb_frame(test, cats))
    final.booster_.save_model(str(RESULTS / "lightgbm_model.txt"))  # used by predict.py

    methods = ["baseline_hist_avg", "baseline_last_week", "ridge", "lightgbm"]
    test_scores = {m: metrics(preds["pickups"], preds[m]) for m in methods}

    # ---- save
    preds.to_parquet(RESULTS / "test_predictions.parquet", index=False)
    imp = pd.Series(final.booster_.feature_importance("gain"), index=LGB_FEATURES)
    (imp / imp.sum()).sort_values(ascending=False).rename("gain_share").to_csv(
        RESULTS / "lightgbm_feature_importance.csv")
    out = {"validation": val_scores, "test": test_scores, "lightgbm_rounds": int(best_iter),
           "rows": {"train": len(train), "valid": len(valid), "test": len(test)}}
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2))

    for split, s in [("VALIDATION (Sep)", val_scores), ("TEST (Oct-Nov)", test_scores)]:
        print(f"\n{split}")
        print(pd.DataFrame(s).T.round(3).to_string())
    print("\nTop LightGBM features (share of gain):")
    print((imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_string())


if __name__ == "__main__":
    main()
