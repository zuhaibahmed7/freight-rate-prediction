"""Time-aware validation, ablations and diagnostics.  Run:  python -m src.validate

Why not random K-fold?  validation.csv is the FUTURE (Nov-Dec 2025) and rates drift over time, so a
random split would leak the daily market level and look far better than reality. Instead we use
expanding-window *forecast* backtests that mimic the real task (train on the past, predict the next 61 days):

    origin 2025-06-01: train Jan-May  -> predict Jun-Jul
    origin 2025-07-01: train Jan-Jun  -> predict Jul-Aug
    origin 2025-08-01: train Jan-Jul  -> predict Aug-Sep
    origin 2025-09-01: train Jan-Aug  -> predict Sep-Oct

Metrics are reported on (a) all rows and (b) rows whose label is not corrupted (see cleaning.py), since the
~1.4% corrupted labels are unpredictable noise that would otherwise dominate MAE/RMSE.
"""
import numpy as np
import pandas as pd

from . import pipeline
from .cleaning import _baseline_design, fit_baseline, repair_features
from .config import OUT, OUTLIER_LOG_THRESHOLD, SEED, TARGET, TRAIN_CSV, VALID_CSV
from .features import set_daily_context

ORIGINS = ["2025-06-01", "2025-07-01", "2025-08-01", "2025-09-01"]
HORIZON_DAYS = 61


def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    y = np.asarray(y)
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e**2)),
            "MAPE_%": 100 * np.mean(np.abs(e) / y), "MedAPE_%": 100 * np.median(np.abs(e) / y)}


def backtest(df, model="blend", fset="core+geo", clean_labels=True, tau=pipeline.LEVEL_TAU_DAYS, origins=ORIGINS):
    """Returns (metrics on clean rows, metrics on all rows, per-row frame)."""
    parts = []
    for o in origins:
        o = pd.Timestamp(o)
        tr = df[df.date < o]
        te = df[(df.date >= o) & (df.date < o + pd.Timedelta(days=HORIZON_DAYS))]
        f = pipeline.fit(tr, model, fset, clean_labels)
        beta = fit_baseline(tr)
        bad = np.abs(np.log(te[TARGET].to_numpy()) - _baseline_design(te) @ beta) >= OUTLIER_LOG_THRESHOLD
        parts.append(pd.DataFrame({"origin": o, "y": te[TARGET].to_numpy(), "p": pipeline.predict(f, te, tau),
                                   "bad": bad, "horizon": (te.date - tr.date.max()).dt.days.to_numpy(),
                                   "pickup": te.pickup.to_numpy(), "delivery": te.delivery.to_numpy(),
                                   "equipment": te.equipment.to_numpy(), "distance": te.distance.to_numpy()}))
    r = pd.concat(parts, ignore_index=True)
    return metrics(r.y[~r.bad], r.p[~r.bad]), metrics(r.y, r.p), r


def _row(label, clean, allr, **extra):
    return {"experiment": label, **extra, **{f"clean_{k}": v for k, v in clean.items()},
            **{f"all_{k}": v for k, v in allr.items()}}


def city_holdout(df, n_rep=5, n_cities=8):
    """Hide 8 random cities (any lane touching them) from training, test on Sep-Oct rows that touch them.
    Mirrors the real validation set, where 8 cities are unseen."""
    cities = np.array(sorted(set(df.pickup) | set(df.delivery)))
    rng = np.random.default_rng(SEED)
    rows = []
    for model in ["lgbm", "georidge", "blend"]:
        rng = np.random.default_rng(SEED)
        agg = []
        for _ in range(n_rep):
            held = set(rng.choice(cities, n_cities, replace=False))
            tr = df[(df.date < "2025-09-01") & ~df.pickup.isin(held) & ~df.delivery.isin(held)]
            te = df[(df.date >= "2025-09-01") & (df.pickup.isin(held) | df.delivery.isin(held))]
            f = pipeline.fit(tr, model, "core+geo")
            bad = np.abs(np.log(te[TARGET].to_numpy()) - _baseline_design(te) @ fit_baseline(tr)) >= OUTLIER_LOG_THRESHOLD
            p = pipeline.predict(f, te)
            agg.append(metrics(te[TARGET].to_numpy()[~bad], p[~bad]))
        rows.append({"model": model, **pd.DataFrame(agg).mean().to_dict()})
    return pd.DataFrame(rows)


def main():
    df = repair_features(pd.read_csv(TRAIN_CSV))
    set_daily_context([df, repair_features(pd.read_csv(VALID_CSV))])
    rows, preds = [], {}

    print("1) feature-set ablation (LightGBM, no level correction)")
    for fs in ["core", "core+geo", "core+market", "core+geo+market", "core+geo+daily_market", "core+geo+cal"]:
        c, a, _ = backtest(df, "lgbm", fs, tau=None); rows.append(_row("features", c, a, setting=fs)); print(fs, round(c["MAPE_%"], 3))

    print("2) model comparison (core+geo, no level correction)")
    for m in ["lgbm", "georidge", "blend"]:
        c, a, _ = backtest(df, m, "core+geo", tau=None); rows.append(_row("model", c, a, setting=m)); print(m, round(c["MAPE_%"], 3))

    print("3) corrupted-label handling (blend, no level correction)")
    for flag in [True, False]:
        c, a, _ = backtest(df, "blend", "core+geo", clean_labels=flag, tau=None)
        rows.append(_row("label_cleaning", c, a, setting=f"drop_corrupted={flag}")); print(flag, round(c["MAPE_%"], 3), round(c["MAE"], 2))

    print("4) recent-level persistence (blend)")
    for tau in [None, 30.0, 60.0, 1e9]:
        c, a, r = backtest(df, "blend", "core+geo", tau=tau)
        rows.append(_row("level_tau", c, a, setting=str(tau) if tau != 1e9 else "inf")); print(tau, round(c["MAPE_%"], 3))
        if tau == pipeline.LEVEL_TAU_DAYS:
            r.to_csv(OUT / "final_backtest_rows.csv", index=False)

    pd.DataFrame(rows).to_csv(OUT / "cv_results.csv", index=False)
    print("5) unseen-city holdout")
    ch = city_holdout(df); ch.to_csv(OUT / "city_holdout.csv", index=False); print(ch.round(3))

    _, _, r = backtest(df, "blend", "core+geo")
    r["dist_bin"] = pd.cut(r.distance, [0, 250, 500, 1000, 2000, 4000])
    r["ape"] = 100 * np.abs(r.p - r.y) / r.y
    r[~r.bad].groupby("dist_bin", observed=True).ape.agg(["mean", "size"]).round(3).to_csv(OUT / "error_by_distance.csv")
    r[~r.bad].groupby("equipment").ape.agg(["mean", "size"]).round(3).to_csv(OUT / "error_by_equipment.csv")
    r.groupby("origin").apply(lambda g: pd.Series(metrics(g.y[~g.bad], g.p[~g.bad]))).round(3).to_csv(OUT / "error_by_origin.csv")
    print("done")


if __name__ == "__main__":
    main()
