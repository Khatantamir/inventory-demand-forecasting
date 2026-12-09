"""Rolling-origin (walk-forward) backtest.

At each origin t the models see weeks 0..t only and forecast t+1..t+H. The
origin then moves forward one week. Learned models are refit every
`refit_every` origins, always on data available at that origin.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import BASELINES, GlobalLightGBM


@dataclass
class BacktestConfig:
    first_origin: int
    last_origin: int
    horizons: tuple[int, ...] = (1, 2, 3, 4)
    refit_every: int = 4


def origins(cfg: BacktestConfig) -> range:
    return range(cfg.first_origin, cfg.last_origin + 1)


def run_backtest(Y, P, skus, weeks, cfg: BacktestConfig, with_lgbm: bool = True, log=print) -> pd.DataFrame:
    """Return long-format predictions: method, origin, h, sku, target_week, y, yhat."""
    T = Y.shape[1]
    rows = []
    lgbm = GlobalLightGBM(cfg.horizons) if with_lgbm else None
    for k, t in enumerate(origins(cfg)):
        if lgbm is not None and k % cfg.refit_every == 0:
            lgbm.fit(Y, P, weeks, t)
            log(f"  refit LightGBM at origin {weeks[t].date()}")
        Yt, Pt = Y[:, : t + 1], P[:, : t + 1]  # nothing after the origin is visible
        for h in cfg.horizons:
            if t + h >= T:
                continue
            preds = {name: fn(Yt, t, h) for name, fn in BASELINES.items()}
            if lgbm is not None:
                preds["lightgbm"] = lgbm.predict(Yt, Pt, weeks[: t + 1], t, h)
                # Chosen on the validation window (see README): averaging the global
                # model with a 13-week mean cut error further than either alone.
                preds["ensemble"] = (preds["lightgbm"] + preds["moving_avg_13"]) / 2
            for name, yhat in preds.items():
                rows.append(pd.DataFrame({
                    "method": name, "origin": weeks[t], "h": h, "sku": skus,
                    "target_week": weeks[t + h], "y": Y[:, t + h], "yhat": yhat,
                }))
    return pd.concat(rows, ignore_index=True)
