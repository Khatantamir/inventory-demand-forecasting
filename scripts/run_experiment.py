"""Reproduce every number and chart in the README.

    python scripts/run_experiment.py            # ~2 minutes on a laptop

Timeline (weekly origins, nothing after an origin is ever visible to a model):
    validation   13 origins  model choices were made here (see README)
    warm-up      13 origins  first errors for the rolling safety-stock σ
    test         26 origins  every reported number comes from here
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from invforecast import backtest, data, features, inventory, metrics  # noqa: E402

OUT = ROOT / "reports"
N_SKUS = 500
TEST_WEEKS = 26
WARMUP_WEEKS = 13  # origins before the test that seed the rolling safety-stock σ
LEAD_TIME = 1  # weeks between ordering and receiving
TARGET_FILL = 0.95
LABELS = {"ensemble": "Ensemble (LightGBM + MA-13)", "lightgbm": "Global LightGBM",
          "moving_avg_13": "13-week moving average", "naive": "Naive (last week)",
          "seasonal_naive": "Seasonal naive", "croston_sba": "Croston (SBA)"}
COLORS = {"ensemble": "#2563eb", "lightgbm": "#7c3aed", "moving_avg_13": "#059669",
          "naive": "#9ca3af", "seasonal_naive": "#d97706", "croston_sba": "#dc2626"}


def main():
    OUT.mkdir(exist_ok=True)
    print("loading data …")
    tx = data.load_transactions()
    sales = data.clean_transactions(tx)
    panel = data.weekly_panel(sales, N_SKUS)
    Y, skus, weeks = features.to_matrix(panel)
    P, _, _ = features.to_matrix(panel, "price")
    T = Y.shape[1]

    test_first = T - 1 - TEST_WEEKS  # last origin T-2 → final h=1 target is the last week
    warmup_first = test_first - WARMUP_WEEKS
    cfg = backtest.BacktestConfig(first_origin=warmup_first - 1, last_origin=T - 2)
    print(f"{len(skus)} SKUs × {T} weeks ({weeks[0].date()} → {weeks[-1].date()})")
    print(f"warm-up origins {weeks[warmup_first].date()}…, test origins {weeks[test_first].date()}…")

    pred = backtest.run_backtest(Y, P, skus, weeks, cfg)
    test_origins = weeks[test_first: T - 1]
    test = pred[pred["origin"].isin(test_origins)]

    # ── accuracy ──
    scale = metrics.naive_scale(Y, skus, test_first)
    acc = test.groupby("method").apply(lambda d: pd.Series(metrics.summarize(d, scale)))
    by_h = test.groupby(["method", "h"]).apply(lambda d: metrics.wape(d["y"], d["yhat"])).unstack()
    classes = data.classify_demand(panel[panel["week"] <= weeks[test_first]])
    by_cls = (test.merge(classes, left_on="sku", right_index=True)
              .groupby(["demand_class", "method"]).apply(lambda d: metrics.wape(d["y"], d["yhat"])).unstack())

    # ── inventory ──
    prices = panel[panel["week"] <= weeks[test_first]].groupby("sku")["price"].median()
    front = inventory.frontier(pred, prices, LEAD_TIME, test_origins[: -LEAD_TIME])
    need = pd.concat([inventory.inventory_at_service(front, t) for t in (0.90, TARGET_FILL)], axis=1)

    results = {
        "data": {"skus": int(len(skus)), "weeks": int(T), "first_week": str(weeks[0].date()),
                 "last_week": str(weeks[-1].date()), "test_origins": len(test_origins)},
        "accuracy": acc.round(4).to_dict(orient="index"),
        "mase_sku_count": int(scale.notna().sum()),
        "wape_by_horizon": by_h.round(4).to_dict(orient="index"),
        "wape_by_demand_class": by_cls.round(4).to_dict(orient="index"),
        "sku_count_by_class": classes.value_counts().to_dict(),
        "inventory_value_needed": need.round(0).to_dict(orient="index"),
        "frontier": front.round(4).to_dict(orient="records"),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(acc.sort_values("WAPE").round(3))
    print(need.round(0))
    plot(front, acc, by_h)


def plot(front, acc, by_h):
    order = acc.sort_values("WAPE").index

    fig, ax = plt.subplots(figsize=(8, 5))
    for m in order:
        g = front[front["method"] == m].sort_values("z")
        ax.plot(g["avg_inventory_value"] / 1000, g["fill_rate"] * 100, "o-", ms=4,
                color=COLORS[m], label=LABELS[m], lw=2.4 if m == "ensemble" else 1.4)
    ax.axhline(TARGET_FILL * 100, color="#6b7280", ls="--", lw=1)
    ax.set_xlabel("Average inventory held (£ thousand)")
    ax.set_ylabel("Fill rate (%)")
    ax.set_title("Service level vs. stock held, 26-week test, 500 SKUs")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "service_vs_inventory.png", dpi=160)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in order:
        ax.plot(by_h.columns, by_h.loc[m] * 100, "o-", color=COLORS[m], label=LABELS[m],
                lw=2.4 if m == "ensemble" else 1.4)
    ax.set_xlabel("Forecast horizon (weeks ahead)")
    ax.set_ylabel("WAPE (%)")
    ax.set_xticks(list(by_h.columns))
    ax.set_title("Forecast error by horizon, 26-week walk-forward test")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9, bbox_to_anchor=(1, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "wape_by_horizon.png", dpi=160)


if __name__ == "__main__":
    main()
