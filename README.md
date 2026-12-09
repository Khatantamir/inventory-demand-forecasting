# Demand Forecasting → Inventory Decisions

[![CI](https://github.com/Khatantamir/inventory-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Khatantamir/inventory-demand-forecasting/actions/workflows/ci.yml)

Forecast weekly demand for 500 products of a real online retailer, then turn each forecast into a reorder policy and measure what it costs in stock held and sales lost.

**Headline (26-week walk-forward test, 500 SKUs):** to reach a 95% fill rate, stocking from a global LightGBM forecast needs **£392k** of average inventory, against **£489k** with a 13-week moving average (**−20%**) and **£529k** with last week's sales (**−26%**).

![Service level vs inventory](reports/service_vs_inventory.png)

Each curve is one forecasting method run through the same reorder policy while the safety factor *z* goes from 0 to 5. Curves further up and to the left serve more demand with less stock.

## Why measure inventory, not just accuracy

Forecast error is a proxy. What a business pays for is stock on the shelf and sales lost when it runs out. In this test the two rankings **disagree**: the ensemble has the lowest error, but the plain LightGBM model needs the least stock. Its forecasts are almost unbiased (−2%), while every averaging method under-forecasts the autumn peak, and safety stock has to make up for that bias.

## Data

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): 1.07M transactions from a UK online gift retailer, Dec 2009 – Dec 2011. It is downloaded at run time and not committed, because it may only be used for non-commercial purposes.

Cleaning (`src/invforecast/data.py`):
- **Cancelled orders are matched and removed.** Dropping the `C…` cancellation invoices alone would leave the original order in the history. One of those was a single 80,995-unit order cancelled minutes later, which would dominate that product's history. The cleaner matches each cancellation to the same customer, product and quantity at the same time or later, and drops 9,509 such sales.
- Non-product lines (postage, fees, manual adjustments, gift vouchers) are dropped.
- Sales are aggregated to a dense SKU × week panel with explicit zeros. The partial final week is dropped. Prices are carried forward only, never back.
- The top 500 SKUs by volume are used. By the Syntetos–Boylan classification, 267 of them are erratic, 146 lumpy, 52 smooth and 35 intermittent.

## Method

**Evaluation protocol.** This is a rolling-origin (walk-forward) backtest. At each weekly origin a model sees only the data up to that week and forecasts 1–4 weeks ahead. Then the origin moves forward one week.

| Window | Origins | Used for |
|---|---|---|
| Validation | 13 (Feb – May 2011) | every modeling choice, including picking the ensemble |
| Warm-up | 13 (Feb – May 2011) | the first errors for the rolling safety-stock σ |
| **Test** | **26 (late May – Nov 2011)** | **every number in this README** |

The test window was not used for any model or parameter choice. Tests in `tests/` check for leakage directly: overwrite every week after the origin with garbage, and features and backtest forecasts must not change.

**Models**
- `naive`: last week's demand
- `seasonal_naive`: the same week last year
- `moving_avg_13`: mean of the last 13 weeks
- `croston_sba`: Croston's method with the Syntetos–Boylan bias correction, a standard method for intermittent demand
- `lightgbm`: one global model per horizon, trained across all SKUs on demand scaled by each SKU's recent mean. Tweedie loss suits demand with many zeros and a long right tail. Features: lags, rolling means and variability, weeks since last sale, last year's same-week demand, a **store-wide seasonal ratio** (how total demand moved between the origin week and the target week one year earlier, far less noisy than any one SKU's history), price relative to its 13-week mean, and calendar. Refit every 4 weeks on data available at that origin.
- `ensemble`: mean of `lightgbm` and `moving_avg_13`, chosen on the validation window

**Inventory policy** (`src/invforecast/inventory.py`). Stock is reviewed weekly with an order-up-to level and a 1-week lead time, and unmet demand is lost:

```
S_t = forecast of demand over weeks t+1 … t+L+1  +  z · σ_t
```

σ_t is the standard deviation of that SKU's forecast errors over the last 13 origins whose outcome was already known at *t*. A fixed estimate from the quiet spring weeks under-protected the Q4 peak; the rolling one adapts without looking ahead. Inventory is valued at each SKU's median pre-test price.

## Results (test window)

**Forecast accuracy**, all horizons pooled:

| Method | WAPE | MASE | Bias |
|---|---:|---:|---:|
| Ensemble (LightGBM + MA-13) | **60.1%** | **0.875** | −8.5% |
| Global LightGBM | 62.2% | 0.907 | **−1.8%** |
| 13-week moving average | 62.8% | 0.922 | −15.3% |
| Croston (SBA) | 70.1% | 0.985 | −16.7% |
| Naive | 74.2% | 1.059 | −6.3% |
| Seasonal naive | 103.8% | 1.394 | +10.3% |

WAPE = Σ\|error\| / Σdemand (volume-weighted). MASE is scaled by each SKU's in-sample naive error, so every SKU counts equally. 29 products launched less than 13 weeks before the test are left out of MASE because their scale is ~0; they stay in WAPE. A negative bias means under-forecasting, which leads to stock-outs.

**Inventory needed for a target fill rate**, average stock value, 500 SKUs:

| Method | 90% fill | 95% fill |
|---|---:|---:|
| Global LightGBM | **£221k** | **£392k** |
| Ensemble | £242k | £435k |
| 13-week moving average | £279k | £489k |
| Croston (SBA) | £281k | £473k |
| Naive | £329k | £529k |
| Seasonal naive | £446k | £677k |

**WAPE by demand class:**

| Method | smooth | erratic | intermittent | lumpy |
|---|---:|---:|---:|---:|
| Ensemble | 47.0% | **64.8%** | **54.8%** | **62.2%** |
| Global LightGBM | 50.0% | 67.0% | 56.8% | 63.4% |
| 13-week moving average | **46.2%** | 66.9% | 55.2% | 68.6% |
| Croston (SBA) | 45.7% | 67.2% | 63.6% | 90.1% |

![WAPE by horizon](reports/wape_by_horizon.png)

### What I take from it
1. **Accuracy and cost disagree.** The ensemble wins on WAPE, but LightGBM needs 10% less stock at 95% service because it is nearly unbiased. Choose the model on the decision you will make with it.
2. **Simple baselines are hard to beat on error alone.** A 13-week mean is within 1 WAPE point of the global LightGBM model. Its weakness only shows up in the bias, and so in inventory.
3. **Last year's same week is a bad forecast here.** With only two years of data and a catalog that changes, too many SKUs have no comparable week a year earlier. The store-wide seasonal ratio keeps the useful part of that signal.
4. **The textbook intermittent-demand method didn't win on intermittent demand.** Croston does well on smooth items, but on intermittent SKUs the models pooling information across products beat it (54.8% vs 63.6% WAPE), and it falls apart on lumpy demand.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/run_experiment.py     # downloads the data, writes reports/ (~1 min)
pytest -q                            # 15 tests, no download needed
```

## Tests

`tests/test_pipeline.py` covers:
- **leakage**: features and backtest forecasts stay unchanged when every week after the origin is overwritten
- training rows only use targets already observed at the origin
- the inventory simulator's lead-time timing
- the rolling σ never uses an unknown error
- metric arithmetic, and MASE excluding new products
- Croston on a known series (this test caught a bad initialization that had doubled the method's forecasts)
- cancellation matching and the weekly panel

## Limitations and next steps

- Two years of history means one seasonal cycle to learn from. More history is the biggest lever.
- A single 1-week lead time and lost-sales assumption. Real suppliers vary, and some customers wait (backorders).
- σ-based safety stock assumes roughly symmetric errors. **Quantile forecasts** (LightGBM quantile loss or conformal intervals) would set stock levels directly and should help lumpy items most.
- No promotion or price-elasticity features. The dataset has prices but no marketing calendar.
- Valuing stock at selling price overstates holding cost. A margin or cost basis would give better money figures.
