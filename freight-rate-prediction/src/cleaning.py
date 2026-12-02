"""Data cleaning: feature repair and detection of corrupted training labels."""
import numpy as np
import pandas as pd

from .config import OUTLIER_LOG_THRESHOLD, TARGET


def repair_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fix feature-level problems found in EDA (applies to train AND validation).

    * weight < 0  -> sign flip, take abs() (|weight| matches the positive-weight distribution)
    * weight NaN  -> kept as NaN plus a `weight_missing` flag (imputed with train median later)
    * market_index NaN -> kept as NaN plus a flag (LightGBM handles NaN natively)
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["weight"] = out["weight"].abs()
    return out


def _baseline_design(df: pd.DataFrame) -> np.ndarray:
    ld = np.log(df["distance"].to_numpy())
    return np.column_stack(
        [np.ones(len(df)), ld, ld**2, (df["equipment"] == "Flatbed"), (df["equipment"] == "Reefer")]
    ).astype(float)


def fit_baseline(train: pd.DataFrame, n_iter: int = 4) -> np.ndarray:
    """Robust (iteratively trimmed) log-log regression: log(rate) ~ log(dist) + log(dist)^2 + equipment."""
    X, y = _baseline_design(train), np.log(train[TARGET].to_numpy())
    keep = np.ones(len(y), bool)
    for _ in range(n_iter):
        beta = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        keep = np.abs(y - X @ beta) < OUTLIER_LOG_THRESHOLD
    return beta


def flag_corrupted_labels(train: pd.DataFrame) -> pd.Series:
    """True for rows whose label is ~0.2-0.45x or ~2.2-4.7x the expected rate."""
    beta = fit_baseline(train)
    resid = np.log(train[TARGET].to_numpy()) - _baseline_design(train) @ beta
    return pd.Series(np.abs(resid) >= OUTLIER_LOG_THRESHOLD, index=train.index, name="corrupted_label")
