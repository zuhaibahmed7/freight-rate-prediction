"""End-to-end fit / predict used by both validation and the final submission."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cleaning import flag_corrupted_labels, repair_features
from .config import TARGET
from .features import FEATURE_SETS, build_features
from .models import MODELS

LEVEL_WINDOW_DAYS = 14   # recent-level estimate uses the last 14 labelled days
LEVEL_TAU_DAYS = 30.0    # decay (days) of that level correction with forecast horizon


@dataclass
class Fitted:
    model: object
    cols: list
    weight_median: float
    level: float          # mean in-sample log-residual over the last LEVEL_WINDOW_DAYS days
    last_date: pd.Timestamp
    n_dropped: int


def fit(train: pd.DataFrame, model="blend", fset="core+geo", clean_labels=True) -> Fitted:
    """`train` must already be passed through repair_features."""
    flag = flag_corrupted_labels(train) if clean_labels else pd.Series(False, index=train.index)
    fit_df = train[~flag]
    med = float(fit_df["weight"].median())
    cols = FEATURE_SETS[fset]
    X, y = build_features(fit_df, med)[cols], np.log(fit_df[TARGET])
    m = MODELS[model]().fit(X, y)
    last = fit_df["date"].max()
    recent = fit_df["date"] > last - pd.Timedelta(days=LEVEL_WINDOW_DAYS)
    level = float((y[recent] - m.predict(X[recent])).mean())
    return Fitted(m, cols, med, level, last, int(flag.sum()))


def predict(f: Fitted, df: pd.DataFrame, tau=LEVEL_TAU_DAYS) -> np.ndarray:
    """Predicted rate in dollars. `tau=None` disables the recent-level correction."""
    log_p = f.model.predict(build_features(df, f.weight_median)[f.cols])
    if tau is not None:
        horizon = (df["date"] - f.last_date).dt.days.clip(lower=0).to_numpy()
        log_p = log_p + f.level * np.exp(-horizon / tau)
    return np.exp(log_p)
