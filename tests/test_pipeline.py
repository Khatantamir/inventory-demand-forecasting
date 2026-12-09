import numpy as np
import pandas as pd
import pytest

from invforecast import backtest, data, features, inventory, metrics, models


def toy_panel(n_skus=6, n_weeks=70, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2020-01-06", periods=n_weeks, freq="W-MON")
    Y = rng.poisson(lam=rng.uniform(1, 30, size=(n_skus, 1)), size=(n_skus, n_weeks)).astype(float)
    Y[0, rng.random(n_weeks) < 0.6] = 0  # one intermittent SKU
    P = np.tile(rng.uniform(1, 5, size=(n_skus, 1)), (1, n_weeks))
    return Y, P, np.array([f"S{i}" for i in range(n_skus)]), weeks


# ── leakage ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("t,h", [(20, 1), (40, 4), (60, 2)])
def test_features_ignore_everything_after_the_origin(t, h):
    Y, P, _, weeks = toy_panel()
    before = features.features_at(Y, P, weeks, t, h)
    Y2, P2 = Y.copy(), P.copy()
    Y2[:, t + 1:] = 1e6  # poison the future
    P2[:, t + 1:] = 1e6
    after = features.features_at(Y2, P2, weeks, t, h)
    pd.testing.assert_frame_equal(before, after)


def test_training_rows_only_use_observed_targets():
    Y, P, _, weeks = toy_panel()
    t = 50
    rows = features.training_rows(Y[:, : t + 1], P[:, : t + 1], weeks[: t + 1], range(t), (1, 2, 3, 4))
    # the latest usable origin for horizon h is t - h
    assert rows.groupby("h").size().to_dict() == {h: (t - h - features.MIN_HISTORY + 1) * Y.shape[0] for h in (1, 2, 3, 4)}


def test_backtest_predictions_do_not_change_when_the_future_changes():
    Y, P, skus, weeks = toy_panel()
    cfg = backtest.BacktestConfig(first_origin=55, last_origin=60, horizons=(1, 2))
    a = backtest.run_backtest(Y, P, skus, weeks, cfg, log=lambda *_: None)
    Y2 = Y.copy()
    Y2[:, 63:] *= 50  # weeks after the last target an origin ≤ 60 could forecast with h ≤ 2
    b = backtest.run_backtest(Y2, P, skus, weeks, cfg, log=lambda *_: None)
    np.testing.assert_allclose(a["yhat"].to_numpy(), b["yhat"].to_numpy())


# ── models ─────────────────────────────────────────────────────────────────

def test_croston_sba_on_a_regular_series():
    y = np.zeros((1, 12))
    y[0, ::3] = 6  # demand of 6 every 3 weeks
    f = models.croston_sba(y, 11, 1, alpha=0.1)
    assert f[0] == pytest.approx((1 - 0.05) * 6 / 3, rel=0.15)


def test_seasonal_naive_uses_same_week_last_year():
    Y = np.arange(60, dtype=float)[None, :]
    assert models.seasonal_naive(Y, 55, 2)[0] == 55 + 2 - 52


def test_global_lightgbm_forecasts_are_non_negative_and_shaped():
    Y, P, _, weeks = toy_panel()
    m = models.GlobalLightGBM((1, 2), n_estimators=30).fit(Y, P, weeks, 60)
    f = m.predict(Y[:, :61], P[:, :61], weeks[:61], 60, 2)
    assert f.shape == (Y.shape[0],) and (f >= 0).all()


# ── metrics ────────────────────────────────────────────────────────────────

def test_wape_and_bias_by_hand():
    y, yhat = np.array([10, 0, 30]), np.array([12, 2, 24])
    assert metrics.wape(y, yhat) == pytest.approx((2 + 2 + 6) / 40)
    assert metrics.bias(y, yhat) == pytest.approx((2 + 2 - 6) / 40)


def test_mase_skips_new_products():
    Y = np.array([[1, 3, 1, 3] * 5, [0] * 18 + [5, 5]], dtype=float)
    scale = metrics.naive_scale(Y, np.array(["old", "new"]), until=19, min_active=13)
    assert scale["old"] == pytest.approx(2.0) and np.isnan(scale["new"])
    df = pd.DataFrame({"sku": ["old", "new"], "y": [3, 5], "yhat": [1, 50]})
    assert metrics.mase(df, scale) == pytest.approx(1.0)


# ── inventory ──────────────────────────────────────────────────────────────

def test_simulation_full_and_zero_service():
    demand = np.full((1, 10), 10.0)
    full = inventory.simulate(np.full((1, 10), 30.0), demand, lead_time=1)
    assert full["served"][0] == full["demand"][0] == 100
    none = inventory.simulate(np.zeros((1, 10)), demand, lead_time=1)
    assert none["served"][0] == 0


def test_orders_arrive_after_the_lead_time():
    # Order-up-to jumps at week 2; with L=2 the extra stock can't be used before week 5.
    S = np.array([[0, 0, 50, 50, 50, 50, 50, 50]], dtype=float)
    demand = np.full((1, 8), 5.0)
    r = inventory.simulate(S, demand, lead_time=2)
    assert r["served"][0] == 5 * 3  # weeks 5, 6, 7


def test_rolling_sigma_only_uses_known_errors():
    origins = pd.date_range("2021-01-04", periods=20, freq="W-MON")
    prot = pd.DataFrame({"method": "m", "sku": "A", "origin": origins,
                         "y": np.r_[np.zeros(10), np.full(10, 1000.0)], "yhat": 0.0})
    sig = inventory.rolling_sigma(prot, origins[10:12], lead_time=1, window=13)
    # at origin 10 the latest known error is origin 8; the big errors start at 10
    assert sig.loc[("m", "A"), origins[10]] == 0.0


# ── data ───────────────────────────────────────────────────────────────────

def test_cancelled_orders_are_removed_and_fees_dropped():
    ts = pd.Timestamp("2011-01-03 10:00")
    tx = pd.DataFrame({
        "invoice": ["1", "C2", "3", "4"],
        "sku": ["23843", "23843", "POST", "22197"],
        "qty": [80995.0, -80995.0, 1.0, 12.0],
        "price": [2.0, 2.0, 18.0, 0.85],
        "customer": [16446.0, 16446.0, 1.0, 2.0],
        "ts": [ts, ts + pd.Timedelta(minutes=5), ts, ts],
    })
    out = data.clean_transactions(tx)
    assert out["sku"].tolist() == ["22197"]


def test_weekly_panel_is_dense_and_drops_partial_last_week():
    ts = pd.to_datetime(["2011-01-03", "2011-01-17", "2011-01-24"])
    sales = pd.DataFrame({"sku": ["A", "A", "A"], "qty": [5.0, 7.0, 1.0], "price": [1.0, 1.2, 1.2], "ts": ts})
    p = data.weekly_panel(sales, n_skus=5)
    assert p["qty"].tolist() == [5.0, 0.0, 7.0]  # week of 01-24 is the (partial) last week
    assert p["price"].tolist() == [1.0, 1.0, 1.2]  # forward-filled, never back-filled
