"""Models. Everything predicts log(posted_rate); callers exp() the output."""
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .config import SEED


def make_lgbm(**kw):
    params = dict(
        n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        objective="regression", random_state=SEED, n_jobs=1, verbose=-1,
    )
    params.update(kw)
    return lgb.LGBMRegressor(**params)


class GeoRidge:
    """Smooth parametric model: ridge on a degree-3 polynomial of
    (log distance, weight, pickup lat/lon, delivery lat/lon) + equipment dummies and equipment x log-distance.
    Smooth in latitude/longitude, so it extrapolates sensibly to cities never seen in training."""

    COLS = ["log_distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

    def __init__(self, alpha=3.0, degree=3):
        self.alpha, self.degree = alpha, degree

    def _parts(self, X):
        Z = X[self.COLS].to_numpy(float)
        eq = np.column_stack([X["equipment_code"] == 1, X["equipment_code"] == 2]).astype(float)
        return Z, eq

    def _design(self, Z, eq):
        return np.hstack([self.scaler_.transform(self.poly_.transform(Z)), eq, eq * Z[:, [0]]])

    def fit(self, X, y):
        Z, eq = self._parts(X)
        self.poly_ = PolynomialFeatures(self.degree, include_bias=False)
        self.scaler_ = StandardScaler().fit(self.poly_.fit_transform(Z))
        self.ridge_ = Ridge(alpha=self.alpha).fit(self._design(Z, eq), y)
        return self

    def predict(self, X):
        Z, eq = self._parts(X)
        return self.ridge_.predict(self._design(Z, eq))


class BlendModel:
    """50/50 average (in log space) of LightGBM and GeoRidge."""

    def __init__(self, w_lgbm=0.5):
        self.w = w_lgbm

    def fit(self, X, y):
        self.lgbm_, self.ridge_ = make_lgbm().fit(X, y), GeoRidge().fit(X, y)
        return self

    def predict(self, X):
        return self.w * self.lgbm_.predict(X) + (1 - self.w) * self.ridge_.predict(X)


MODELS = {"lgbm": make_lgbm, "georidge": GeoRidge, "blend": BlendModel}
