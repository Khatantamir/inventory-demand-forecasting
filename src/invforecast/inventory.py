"""Turn forecasts into stocking decisions and measure what they cost.

Policy: periodic review every week with an order-up-to level (R, S). An order
placed at the end of week t arrives at the start of week t + L + 1, so stock on
hand plus on order must cover demand over the protection interval t+1 … t+L+1:

    S_t = Σ_{h=1}^{L+1} ŷ_{t,h}  +  z · σ

σ is the standard deviation of that SKU's protection-interval forecast error
over the most recent 13 origins whose outcome is already known at time t, so it
never uses the future and follows the seasonal rise in volatility. Unmet
demand is lost (retail stock-out). We report the fill rate (share of demand
served from stock) against the average value of stock held; sweeping z traces
each method's service-vs-inventory frontier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def protection_forecasts(pred: pd.DataFrame, lead_time: int) -> pd.DataFrame:
    """Sum h = 1 … L+1 forecasts (and actuals) per method, origin and SKU."""
    d = pred[pred["h"] <= lead_time + 1]
    g = d.groupby(["method", "origin", "sku"])
    out = g[["y", "yhat"]].sum()
    out = out[g["h"].nunique() == lead_time + 1]  # drop origins missing a horizon
    return out.reset_index()


def rolling_sigma(prot: pd.DataFrame, origins, lead_time: int, window: int = 13) -> pd.DataFrame:
    """σ for every (method, sku, origin) from errors already observable at that origin.

    The protection-interval error of origin u is only known L+1 weeks later, so
    at origin t we use origins u ≤ t − (L+1), the most recent `window` of them.
    A rolling estimate tracks the seasonal rise in volatility that a fixed
    low-season estimate misses.
    """
    origins = pd.DatetimeIndex(sorted(origins))
    e = (prot.assign(e=prot["y"] - prot["yhat"])
         .pivot_table(index=["method", "sku"], columns="origin", values="e"))
    all_origins = e.columns
    out = {}
    for t in origins:
        cutoff = t - pd.Timedelta(weeks=lead_time + 1)
        cols = all_origins[all_origins <= cutoff][-window:]
        out[t] = e[cols].std(axis=1, ddof=1)
    return pd.DataFrame(out).fillna(0.0)


def simulate(order_up_to: np.ndarray, demand: np.ndarray, lead_time: int) -> dict:
    """Lost-sales (R=1, S) simulation for many SKUs at once.

    order_up_to[i, k]: level set at the end of week k; demand[i, k]: demand in week k.
    Stock starts at the first order-up-to level.
    """
    n, K = demand.shape
    on_hand = order_up_to[:, 0].astype(float).copy()
    pipeline = np.zeros((n, K + lead_time + 2))
    served = np.zeros(n)
    held = np.zeros(n)
    for k in range(K):
        on_hand += pipeline[:, k]
        sold = np.minimum(on_hand, demand[:, k])
        on_hand -= sold
        served += sold
        held += on_hand
        position = on_hand + pipeline[:, k + 1:].sum(axis=1)
        order = np.maximum(0.0, order_up_to[:, k] - position)
        pipeline[:, k + lead_time + 1] += order
    return {"served": served, "demand": demand.sum(axis=1), "avg_on_hand": held / K}


def frontier(pred: pd.DataFrame, prices: pd.Series, lead_time: int, sim_origins,
             zs=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)) -> pd.DataFrame:
    """Fill rate and average inventory value for each method and safety factor z."""
    prot = protection_forecasts(pred, lead_time)
    sigma = rolling_sigma(prot, sim_origins, lead_time)
    sim = prot[prot["origin"].isin(sim_origins)]
    # Actual demand in each simulated week (= each origin week), from any h=1 row.
    actual = (pred[(pred["h"] == 1) & pred["target_week"].isin(sim_origins)]
              .drop_duplicates(["sku", "target_week"])
              .pivot(index="sku", columns="target_week", values="y"))

    rows = []
    for method, g in sim.groupby("method"):
        f = g.pivot(index="sku", columns="origin", values="yhat").sort_index(axis=1)
        # step k: week origin_k's demand arrives, then S is set from origin_k's forecasts
        dem = actual.reindex(index=f.index, columns=f.columns)
        if dem.isna().any().any():
            raise ValueError("missing actual demand for a simulated week; start the backtest earlier")
        sig = sigma.loc[method].reindex(index=f.index, columns=f.columns).fillna(0.0).to_numpy()
        price = prices.reindex(f.index).fillna(0.0).to_numpy()
        for z in zs:
            r = simulate(np.maximum(0, f.to_numpy() + z * sig), dem.to_numpy(), lead_time)
            rows.append({"method": method, "z": z,
                         "fill_rate": r["served"].sum() / r["demand"].sum(),
                         "avg_inventory_value": float((r["avg_on_hand"] * price).sum())})
    return pd.DataFrame(rows)


def inventory_at_service(front: pd.DataFrame, target: float) -> pd.Series:
    """Interpolated inventory value each method needs to reach a target fill rate."""
    out = {}
    for m, g in front.sort_values("fill_rate").groupby("method"):
        fr, inv = g["fill_rate"].to_numpy(), g["avg_inventory_value"].to_numpy()
        out[m] = float(np.interp(target, fr, inv)) if fr.min() <= target <= fr.max() else np.nan
    return pd.Series(out, name=f"inventory_at_{target:.0%}")
