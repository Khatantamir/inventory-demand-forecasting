"""Forecast accuracy metrics. All take long-format frames with columns sku, y, yhat."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y, yhat) -> float:
    """Weighted absolute percentage error: Σ|e| / Σy. Volume-weighted, defined with zeros."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(yhat - y).sum() / y.sum())


def bias(y, yhat) -> float:
    """Σ(ŷ − y) / Σy. Positive means over-forecasting (excess stock), negative means stock-outs."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float((yhat - y).sum() / y.sum())


def mase(df: pd.DataFrame, naive_scale: pd.Series) -> float:
    """Mean over SKUs of MAE / in-sample one-step naive MAE (Hyndman & Koehler 2006).

    Scale-free, so every SKU counts equally regardless of volume. < 1 beats the
    naive method's in-sample error.
    """
    mae = df.assign(ae=(df["yhat"] - df["y"]).abs()).groupby("sku")["ae"].mean()
    scale = naive_scale.reindex(mae.index)
    ok = scale.notna() & (scale > 0)
    return float((mae[ok] / scale[ok]).mean())


def naive_scale(Y: np.ndarray, skus: np.ndarray, until: int, min_active: int = 13) -> pd.Series:
    """In-sample MAE of the one-step naive forecast over each SKU's active history ≤ until.

    History starts at the SKU's first sale. SKUs launched fewer than `min_active`
    weeks before `until` get NaN: their scale would be ~0 and a single new
    product would dominate the average, so MASE excludes them (WAPE does not).
    """
    out = np.full(Y.shape[0], np.nan)
    for i, y in enumerate(Y[:, : until + 1]):
        nz = np.flatnonzero(y)
        if len(nz) and until - nz[0] + 1 >= min_active:
            out[i] = np.abs(np.diff(y[nz[0]:])).mean()
    return pd.Series(out, index=skus)


def summarize(df: pd.DataFrame, scale: pd.Series) -> dict:
    return {"WAPE": wape(df["y"], df["yhat"]), "MASE": mase(df, scale), "Bias": bias(df["y"], df["yhat"])}
