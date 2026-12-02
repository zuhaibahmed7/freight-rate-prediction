"""Feature engineering. Same function is used for train, validation and the December chart."""
import numpy as np
import pandas as pd

EARTH_R_MI = 3958.8
EQUIP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "haversine", "d_lat", "d_lon", "bearing_sin", "bearing_cos"]
CORE = ["distance", "log_distance", "equipment_code", "weight", "weight_missing", "weight_was_negative"]
MARKET = ["market_index", "market_index_missing", "quote_signal"]
CALENDAR = ["dow", "month", "day_of_year"]
DAILY_MARKET = ["mi_daily", "mi_ma7", "mi_ma30"]   # date-level averages of market_index (ablation only)

FEATURE_SETS = {
    "core": CORE,
    "core+geo": CORE + GEO,
    "core+market": CORE + MARKET,
    "core+geo+market": CORE + GEO + MARKET,
    "core+geo+market+cal": CORE + GEO + MARKET + CALENDAR,
    "core+geo+cal": CORE + GEO + CALENDAR,
    "core+geo+daily_market": CORE + GEO + DAILY_MARKET,
}

_DAILY = None


def set_daily_context(frames):
    """Build per-date market_index averages from *unlabelled features* of every available row
    (train + validation). Only used by the 'daily_market' ablation."""
    global _DAILY
    allf = pd.concat(frames)
    d = allf.groupby("date")["market_index"].mean().sort_index().rename("mi_daily").to_frame()
    d["mi_ma7"] = d["mi_daily"].rolling(7, min_periods=1).mean()
    d["mi_ma30"] = d["mi_daily"].rolling(30, min_periods=1).mean()
    _DAILY = d


def _haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R_MI * np.arcsin(np.sqrt(h))


def build_features(df: pd.DataFrame, weight_median: float) -> pd.DataFrame:
    """Expects output of cleaning.repair_features (so weight is already abs())."""
    f = pd.DataFrame(index=df.index)
    f["distance"] = df["distance"]
    f["log_distance"] = np.log(df["distance"])
    f["equipment_code"] = df["equipment"].map(EQUIP).astype(int)
    f["weight"] = df["weight"].fillna(weight_median)
    f["weight_missing"] = df["weight_missing"]
    f["weight_was_negative"] = df["weight_was_negative"]
    f["market_index"] = df["market_index"]
    f["market_index_missing"] = df["market_index_missing"]
    f["quote_signal"] = df["quote_signal"]
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        f[c] = df[c]
    f["haversine"] = _haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    f["d_lat"] = df.delivery_lat - df.pickup_lat
    f["d_lon"] = df.delivery_lon - df.pickup_lon
    ang = np.arctan2(f["d_lon"], f["d_lat"])
    f["bearing_sin"], f["bearing_cos"] = np.sin(ang), np.cos(ang)
    f["dow"] = df["date"].dt.dayofweek
    f["month"] = df["date"].dt.month
    f["day_of_year"] = df["date"].dt.dayofyear
    if _DAILY is not None:
        d = _DAILY.reindex(df["date"].values)
        for c in DAILY_MARKET:
            f[c] = d[c].values
    return f
