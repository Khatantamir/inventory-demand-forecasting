"""Forecasters. Each takes the demand matrix up to origin t and returns h-step forecasts per SKU."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import SEASON, features_at, training_rows


def naive(Y, t, h, **_):
    return Y[:, t].copy()


def seasonal_naive(Y, t, h, **_):
    seas = t + h - SEASON
    return Y[:, seas].copy() if seas >= 0 else naive(Y, t, h)


def moving_average(Y, t, h, window=13, **_):
    return Y[:, max(0, t - window + 1): t + 1].mean(axis=1)


def croston_sba(Y, t, h, alpha=0.1, **_):
    """Croston's method with the Syntetos-Boylan bias correction, for intermittent demand.

    Smooths non-zero demand sizes and inter-demand intervals separately; the
    forecast is size / interval × (1 − α/2). Flat over the horizon.
    """
    out = np.zeros(Y.shape[0])
    for i, y in enumerate(Y[:, : t + 1]):
        nz = np.flatnonzero(y)
        if len(nz) == 0:
            continue
        # Start the interval at the observed mean interval: starting at the gap
        # before the first sale (often 1) biases forecasts high for a long time.
        z, p = y[nz[0]], (t + 1) / len(nz)
        for prev, cur in zip(nz[:-1], nz[1:]):
            z += alpha * (y[cur] - z)
            p += alpha * ((cur - prev) - p)
        out[i] = (1 - alpha / 2) * z / p
    return out


class GlobalLightGBM:
    """One gradient-boosted model per horizon, trained across all SKUs on scaled demand.

    Refit at each origin on every (origin, horizon) pair whose target is already
    observed, so the backtest never sees the future. Tweedie loss suits demand
    with many zeros and a long right tail.
    """

    PARAMS = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05,
                  n_estimators=400, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_lambda=1.0, verbose=-1, random_state=0)

    def __init__(self, horizons, train_window=78, **params):
        self.horizons = list(horizons)
        self.train_window = train_window
        self.params = {**self.PARAMS, **params}
        self._fitted_at = None
        self._models = {}

    def fit(self, Y, P, weeks, t):
        import lightgbm as lgb

        origins = range(max(0, t - self.train_window), t)
        rows = training_rows(Y[:, : t + 1], P[:, : t + 1], weeks[: t + 1], origins, self.horizons)
        self._models = {}
        for h in self.horizons:
            d = rows[rows["h"] == h]
            X, y, w = d.drop(columns=["y", "_scale", "h"]), d["y"], d["_scale"]
            self._models[h] = lgb.LGBMRegressor(**self.params).fit(X, y, sample_weight=w)
        self._fitted_at = t
        return self

    def predict(self, Y, P, weeks, t, h):
        X = features_at(Y, P, weeks, t, h)
        s = X.pop("_scale").to_numpy()
        pred = self._models[h].predict(X.drop(columns=["h"]))
        return np.clip(pred, 0, None) * s

    def feature_importance(self, h=1) -> pd.Series:
        m = self._models[h]
        return pd.Series(m.booster_.feature_importance("gain"), index=m.booster_.feature_name()).sort_values(ascending=False)


BASELINES = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "moving_avg_13": moving_average,
    "croston_sba": croston_sba,
}
