"""Leak-free direct multi-horizon features.

Every row is (sku, origin t, horizon h): features use only weeks ≤ t, the target
is demand in week t + h. Demand is divided by a per-SKU scale (mean of the last
13 weeks up to t) so one global model can learn across SKUs whose volumes differ
by orders of magnitude.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

LAGS = range(1, 9)
WINDOWS = (4, 8, 13, 26)
SEASON = 52
SCALE_WINDOW = 13
MIN_HISTORY = 13


def to_matrix(panel: pd.DataFrame, col: str = "qty") -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    wide = panel.pivot(index="sku", columns="week", values=col).sort_index(axis=1)
    return wide.to_numpy(dtype=float), wide.index.to_numpy(), pd.DatetimeIndex(wide.columns)


def _trailing(Y: np.ndarray, t: int, w: int) -> np.ndarray:
    return Y[:, max(0, t - w + 1): t + 1]


def scale_at(Y: np.ndarray, t: int) -> np.ndarray:
    s = _trailing(Y, t, SCALE_WINDOW).mean(axis=1)
    fallback = Y[:, : t + 1].mean(axis=1)
    return np.where(s > 0, s, np.where(fallback > 0, fallback, 1.0))


def features_at(Y: np.ndarray, P: np.ndarray, weeks: pd.DatetimeIndex, t: int, h: int) -> pd.DataFrame:
    """Feature rows for every SKU at origin t (0-based week index), horizon h."""
    n = Y.shape[0]
    s = scale_at(Y, t)
    f: dict[str, np.ndarray] = {"h": np.full(n, h)}
    for k in LAGS:
        f[f"lag_{k}"] = Y[:, t - k + 1] / s if t - k + 1 >= 0 else np.full(n, np.nan)
    for w in WINDOWS:
        win = _trailing(Y, t, w)
        f[f"mean_{w}"] = win.mean(axis=1) / s
    f["std_8"] = _trailing(Y, t, 8).std(axis=1) / s
    f["zero_share_13"] = (_trailing(Y, t, 13) == 0).mean(axis=1)

    since = np.full(n, float(t + 1))
    nz = Y[:, : t + 1] > 0
    has = nz.any(axis=1)
    last_idx = t - np.argmax(nz[:, ::-1], axis=1)
    since[has] = (t - last_idx)[has]
    f["weeks_since_sale"] = since

    seas = t + h - SEASON  # same calendar week last year, aligned to the target
    f["seasonal_lag"] = Y[:, seas] / s if seas >= 0 else np.full(n, np.nan)
    f["seasonal_mean3"] = (Y[:, max(0, seas - 1): seas + 2].mean(axis=1) / s) if seas >= 1 else np.full(n, np.nan)

    # Store-wide seasonality from last year: how total demand moved from the
    # origin's week to the target's week, one year earlier. Aggregating across
    # SKUs gives a far less noisy seasonal signal than any single SKU's history.
    total = Y[:, : t + 1].sum(axis=0)
    base = t - SEASON
    if base >= 3:
        ref = total[base - 3: base + 1].mean()
        f["store_season_ratio"] = np.full(n, total[seas] / ref if ref > 0 else np.nan)
        sku_ref = Y[:, base - 3: base + 1].mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f["sku_season_ratio"] = np.where(sku_ref > 0, Y[:, seas] / sku_ref, np.nan)
    else:
        f["store_season_ratio"] = np.full(n, np.nan)
        f["sku_season_ratio"] = np.full(n, np.nan)
    recent = total[max(0, t - 3): t + 1].mean()
    f["store_trend_13"] = np.full(n, recent / total[max(0, t - 12): t + 1].mean())

    p_now = P[:, t]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p_ref = np.nanmean(_trailing(P, t, 13), axis=1)
    f["price_ratio_13"] = p_now / p_ref
    f["log_price"] = np.log1p(p_now)
    f["log_scale"] = np.log1p(s)

    target_week = weeks[t] + pd.Timedelta(weeks=h)
    f["week_of_year"] = np.full(n, target_week.isocalendar().week)
    f["month"] = np.full(n, target_week.month)
    return pd.DataFrame(f).assign(_scale=s)


def training_rows(Y, P, weeks, origins, horizons) -> pd.DataFrame:
    """Stack feature rows with their (scaled) targets for every origin/horizon whose target is observed."""
    T = Y.shape[1]
    parts = []
    for t in origins:
        for h in horizons:
            if t + h >= T or t < MIN_HISTORY:
                continue
            X = features_at(Y, P, weeks, t, h)
            X["y"] = Y[:, t + h] / X["_scale"].to_numpy()
            parts.append(X)
    return pd.concat(parts, ignore_index=True)
