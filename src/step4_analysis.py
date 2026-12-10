"""Stage 4: error analysis on the test months and figures for the webpage.

Reads results/test_predictions.parquet (from stage 3). Writes
- results/error_breakdown.csv    MAE by condition for every method
- results/station_errors.csv     MAE per station, baseline vs LightGBM
- results/worst_hours.csv        biggest LightGBM misses
- results/bootstrap.json         95% CI for the MAE gain over the baseline
- docs/figures/*.png             charts used on the webpage
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES, PROCESSED, RESULTS, SEED

METHODS = {"baseline_hist_avg": "Historical average",
           "baseline_last_week": "Same hour last week",
           "ridge": "Ridge regression",
           "lightgbm": "LightGBM"}

# Palette (validated reference palette, light mode)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def mae(df, m):
    return (df["pickups"] - df[m]).abs().mean()


def breakdown(p):
    conds = {
        "All test hours": p.index == p.index,
        "Weekdays": p["is_offday"] == 0,
        "Weekends & holidays": p["is_offday"] == 1,
        "Holidays only": p["is_holiday"] == 1,
        "Rain (>0.1 mm/h)": p["is_raining"] == 1,
        "Heavy rain (>2 mm/h)": p["precipitation"] > 2,
        "Cold (<5 °C)": p["temperature_2m"] < 5,
        "Rush hours (7-9am, 4-7pm)": p["hour_of_day"].isin([7, 8, 9, 16, 17, 18, 19]),
        "Night (0-5am)": p["hour_of_day"].isin(range(0, 6)),
    }
    rows = []
    for name, mask in conds.items():
        sub = p[mask]
        row = {"condition": name, "hours": len(sub), "mean_pickups": sub["pickups"].mean()}
        row.update({m: mae(sub, m) for m in METHODS})
        row["lgbm_gain_vs_hist_avg_pct"] = 100 * (1 - row["lightgbm"] / row["baseline_hist_avg"])
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_gain(p, n=2000):
    """Block bootstrap over test DAYS (hours within a day are correlated)."""
    p = p.assign(day=p["hour"].dt.normalize(),
                 e_base=(p["pickups"] - p["baseline_hist_avg"]).abs(),
                 e_lgb=(p["pickups"] - p["lightgbm"]).abs())
    daily = p.groupby("day")[["e_base", "e_lgb"]].agg(["sum", "count"])
    sb, sl, cnt = (daily[("e_base", "sum")].to_numpy(), daily[("e_lgb", "sum")].to_numpy(),
                   daily[("e_base", "count")].to_numpy())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(sb), size=(n, len(sb)))
    diff = (sb[idx].sum(1) - sl[idx].sum(1)) / cnt[idx].sum(1)
    gain = 100 * (1 - sl[idx].sum(1) / sb[idx].sum(1))
    return {"days": int(len(sb)), "resamples": n,
            "mae_reduction": float((sb.sum() - sl.sum()) / cnt.sum()),
            "mae_reduction_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "pct_gain_ci95": [float(np.percentile(gain, 2.5)), float(np.percentile(gain, 97.5))],
            "share_resamples_lgbm_better": float((diff > 0).mean())}


# ---------------- figures
def fig_method_mae(scores):
    order = list(METHODS)
    vals = [scores[m]["MAE"] for m in order]
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    colors = [GRAY, GRAY, BLUE, BLUE]
    y = np.arange(len(order))[::-1]
    ax.barh(y, vals, color=colors, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.03, yi, f"{v:.2f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [METHODS[m] for m in order])
    ax.set_xlabel("Mean absolute error (pickups per station-hour)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title("Forecast error by method, test months (Oct–Nov 2026)")
    ax.text(0, -0.42, "Gray = non-AI baselines; blue = ML models. Lower is better.",
            transform=ax.transAxes, color=INK2, fontsize=8)
    fig.savefig(FIGURES / "mae_by_method.png")
    plt.close(fig)


def fig_example_week(p, stations):
    sid = stations.iloc[0]["station_id"]
    name = stations.iloc[0]["name"]
    wk = p[(p["station_id"] == sid) & (p["hour"] >= "2026-10-12") & (p["hour"] < "2026-10-19")]
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.plot(wk["hour"], wk["pickups"], color=INK, lw=1.4, label="Actual")
    ax.plot(wk["hour"], wk["baseline_hist_avg"], color=ORANGE, lw=1.6, label="Historical average")
    ax.plot(wk["hour"], wk["lightgbm"], color=BLUE, lw=1.6, label="LightGBM")
    ax.set_ylabel("Pickups per hour")
    ax.set_title(f"One test week at {name}")
    ax.legend(loc="upper left", ncols=3, fontsize=8.5)
    ax.set_ylim(0, wk[["pickups", "baseline_hist_avg", "lightgbm"]].max().max() * 1.25)
    fig.autofmt_xdate()
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %b %d"))
    fig.savefig(FIGURES / "example_week.png")
    plt.close(fig)


def fig_by_hour(p):
    h = p.groupby("hour_of_day").apply(
        lambda d: pd.Series({m: mae(d, m) for m in ["baseline_hist_avg", "lightgbm"]}),
        include_groups=False)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.plot(h.index, h["baseline_hist_avg"], color=ORANGE, lw=2, marker="o", ms=3.5,
            label="Historical average")
    ax.plot(h.index, h["lightgbm"], color=BLUE, lw=2, marker="o", ms=3.5, label="LightGBM")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_xticks(range(0, 24, 3), [f"{x}:00" for x in range(0, 24, 3)])
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylabel("MAE (pickups)")
    ax.set_title("Forecast error by hour of day, test months")
    fig.savefig(FIGURES / "mae_by_hour.png")
    plt.close(fig)


def fig_conditions(br):
    br = br[br["condition"] != "All test hours"].iloc[::-1]
    y = np.arange(len(br))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(y + 0.19, br["baseline_hist_avg"], height=0.36, color=ORANGE, label="Historical average")
    ax.barh(y - 0.19, br["lightgbm"], height=0.36, color=BLUE, label="LightGBM")
    for yi, (b, l, g) in enumerate(zip(br["baseline_hist_avg"], br["lightgbm"],
                                       br["lgbm_gain_vs_hist_avg_pct"])):
        label = "±0%" if abs(g) < 0.5 else f"{g:+.0f}%"
        ax.text(max(b, l) + 0.08, yi, label, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [f"{c}  (n={n:,})" for c, n in zip(br["condition"], br["hours"])], fontsize=8.5)
    ax.set_xlabel("MAE (pickups per station-hour)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, br[["baseline_hist_avg", "lightgbm"]].max().max() * 1.25)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Where the model helps: error by condition, test months")
    ax.text(0, -0.22, "Percent = LightGBM error reduction vs. historical average. "
            "n = station-hours.", transform=ax.transAxes, color=INK2, fontsize=8)
    fig.savefig(FIGURES / "mae_by_condition.png")
    plt.close(fig)


def fig_stations(st):
    st = st.sort_values("gain_pct")
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    colors = [ORANGE if g < 0 else BLUE for g in st["gain_pct"]]
    ax.bar(range(len(st)), st["gain_pct"], color=colors, width=0.8)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks([])
    ax.set_xlabel(f"Each bar is one of the {len(st)} stations, sorted")
    ax.set_ylabel("Error reduction vs.\nhistorical average (%)")
    ax.set_title("LightGBM improvement by station, test months")
    n_worse = int((st["gain_pct"] < 0).sum())
    note = (f"Orange = LightGBM worse than the baseline ({n_worse} stations)." if n_worse else
            f"LightGBM beat the baseline at all {len(st)} stations "
            f"(range {st['gain_pct'].min():.0f}%–{st['gain_pct'].max():.0f}%).")
    ax.text(0, -0.2, note, transform=ax.transAxes, color=INK2, fontsize=8)
    fig.savefig(FIGURES / "gain_by_station.png")
    plt.close(fig)


def fig_importance():
    imp = pd.read_csv(RESULTS / "lightgbm_feature_importance.csv", index_col=0)["gain_share"]
    labels = {"same_hour_mean_7d": "Same-hour avg., past 7 days", "lag_168h": "Same hour last week",
              "hour_of_day": "Hour of day", "lag_24h": "Same hour yesterday",
              "station_id": "Station", "temperature_2m": "Temperature",
              "precipitation": "Precipitation", "day_of_week": "Day of week",
              "prev_day_total": "Yesterday's total pickups", "wind_speed_10m": "Wind speed",
              "is_offday": "Weekend/holiday", "is_holiday": "Holiday", "snowfall": "Snowfall",
              "is_raining": "Raining (yes/no)"}
    imp = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.barh(range(len(imp)), imp.values * 100, color=BLUE, height=0.6)
    for i, v in enumerate(imp.values * 100):
        ax.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(range(len(imp)), [labels.get(k, k) for k in imp.index], fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, imp.max() * 100 * 1.15)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("What LightGBM relies on (top 10 features)")
    fig.savefig(FIGURES / "feature_importance.png")
    plt.close(fig)


def main():
    src = RESULTS / "test_predictions.parquet"
    if not src.exists():
        sys.exit(f"Missing {src}. Run python src/step3_train_eval.py first.")
    p = pd.read_parquet(src)
    stations = pd.read_csv(PROCESSED / "stations.csv")
    scores = json.loads((RESULTS / "metrics.json").read_text())["test"]
    FIGURES.mkdir(parents=True, exist_ok=True)

    br = breakdown(p)
    br.round(3).to_csv(RESULTS / "error_breakdown.csv", index=False)

    st = p.groupby("station_id").apply(
        lambda d: pd.Series({"mean_pickups": d["pickups"].mean(),
                             "mae_hist_avg": mae(d, "baseline_hist_avg"),
                             "mae_lightgbm": mae(d, "lightgbm")}), include_groups=False).reset_index()
    st["gain_pct"] = 100 * (1 - st["mae_lightgbm"] / st["mae_hist_avg"])
    st = st.merge(stations[["station_id", "name"]], on="station_id")
    st.sort_values("gain_pct").round(3).to_csv(RESULTS / "station_errors.csv", index=False)

    p["lgb_error"] = p["lightgbm"] - p["pickups"]
    worst = (p.assign(abs_err=p["lgb_error"].abs())
             .nlargest(20, "abs_err")
             .merge(stations[["station_id", "name"]], on="station_id"))
    worst["hour"] = worst["hour"].dt.strftime("%Y-%m-%d %H:%M")
    worst[["hour", "name", "pickups", "lightgbm", "baseline_hist_avg", "temperature_2m",
           "precipitation", "is_holiday"]].round(1).to_csv(RESULTS / "worst_hours.csv", index=False)

    boot = bootstrap_gain(p)
    (RESULTS / "bootstrap.json").write_text(json.dumps(boot, indent=2))

    fig_method_mae(scores)
    fig_example_week(p, stations)
    fig_by_hour(p)
    fig_conditions(br)
    fig_stations(st)
    fig_importance()

    print(br.round(2).to_string(index=False))
    print("\nBootstrap:", json.dumps(boot, indent=1))
    print("\nStations where LightGBM is worse:")
    print(st[st["gain_pct"] < 0][["name", "mean_pickups", "mae_hist_avg", "mae_lightgbm",
                                  "gain_pct"]].round(2).to_string(index=False))
    print("\nWorst 10 LightGBM misses:")
    print(worst.head(10)[["hour", "name", "pickups", "lightgbm", "baseline_hist_avg",
                          "precipitation"]].round(1).to_string(index=False))
    print(f"\nFigures written to {FIGURES}")


if __name__ == "__main__":
    main()
