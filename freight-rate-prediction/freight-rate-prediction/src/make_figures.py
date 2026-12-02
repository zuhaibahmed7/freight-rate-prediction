"""Figures for the report (saved to report/figures). Run after src.validate."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from .cleaning import _baseline_design, fit_baseline, flag_corrupted_labels, repair_features
from .config import OUT, ROOT, TARGET, TRAIN_CSV

FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
TEAL, GREY, RED = "#064A56", "#9DAFB3", "#C0392B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def main():
    df = repair_features(pd.read_csv(TRAIN_CSV))
    beta = fit_baseline(df)
    df["res"] = np.log(df[TARGET]) - _baseline_design(df) @ beta
    bad = flag_corrupted_labels(df)

    # 1. corrupted labels ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    mult = np.exp(df.res)
    bins = np.exp(np.linspace(-1.9, 1.9, 120))
    ax.hist(mult[~bad], bins=bins, color=TEAL, label=f"clean labels ({(~bad).sum():,})")
    ax.hist(mult[bad], bins=bins, color=RED, label=f"corrupted labels ({bad.sum()})")
    ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([0.2, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.2×", "0.5×", "1×", "2×", "4×"])
    ax.set_yscale("log"); ax.set_xlabel("posted_rate ÷ expected rate (distance + equipment baseline)"); ax.set_ylabel("loads (log scale)")
    ax.set_title("1.4% of training labels are off by ~2.2–4.7× (up or down)", loc="left", fontweight="bold")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "fig1_label_corruption.png"); plt.close(fig)

    # 2. daily price level vs market_index -------------------------------------------------
    c = df[~bad].copy()
    P, D = pd.get_dummies(c.pickup).astype(float), pd.get_dummies(c.delivery).astype(float)
    X = np.hstack([P.values, D.values]); c["r"] = c.res.values - X @ np.linalg.lstsq(X, c.res.values, rcond=None)[0]
    daily = c.groupby("date").agg(level=("r", "mean"), mi=("market_index", "mean"))
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    ax.plot(daily.index, 100 * daily.level.rolling(5, center=True, min_periods=1).mean(), color=TEAL, lw=2, label="daily rate level (5-day avg, % vs. norm)")
    ax.axhline(0, color=GREY, lw=0.8); ax.set_ylabel("rate level (%)")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot(daily.index, daily.mi.rolling(5, center=True, min_periods=1).mean(), color=RED, lw=1.6, ls="--", label="daily market_index")
    ax2.set_ylabel("market_index")
    ax.set_title("market_index co-moves with the price level, but the mapping shifts over time", loc="left", fontweight="bold", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "fig2_level_vs_market_index.png"); plt.close(fig)

    # 3. ablation bars -----------------------------------------------------------------------
    cv = pd.read_csv(OUT / "cv_results.csv")
    f = cv[cv.experiment == "features"].set_index("setting")["clean_MAPE_%"]
    order = ["core", "core+market", "core+geo", "core+geo+market", "core+geo+daily_market", "core+geo+cal"]
    names = ["core\n(dist, equip, wt)", "core\n+ market/quote", "core\n+ geo", "core + geo\n+ market/quote", "core + geo\n+ daily mkt idx", "core + geo\n+ calendar"]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    cols = [TEAL if o == "core+geo" else GREY for o in order]
    b = ax.bar(range(len(order)), [f[o] for o in order], color=cols)
    for r, o in zip(b, order):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.04, f"{f[o]:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(names, fontsize=7); ax.set_ylabel("MAPE, 61-day forecasts (%)")
    ax.set_title("Out-of-time ablation (LightGBM): geography helps, market & calendar features hurt", loc="left", fontweight="bold", fontsize=9.5)
    fig.tight_layout(); fig.savefig(FIG / "fig3_feature_ablation.png"); plt.close(fig)

    # 4. predicted vs actual on backtest ----------------------------------------------------------
    r = pd.read_csv(OUT / "final_backtest_rows.csv"); r = r[~r.bad.astype(bool)]
    fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=200)
    ax.scatter(r.y, r.p, s=2, alpha=0.15, color=TEAL, rasterized=True)
    lim = [50, 8000]; ax.plot(lim, lim, color=RED, lw=1); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("actual rate ($)"); ax.set_ylabel("predicted rate ($)"); ax.set_title("Backtest: predicted vs actual", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "fig4_pred_vs_actual.png"); plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
