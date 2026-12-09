"""Load Online Retail II and turn transactions into a weekly SKU demand panel.

Source: UCI Online Retail II (Chen, 2019), a UK online gift retailer's
transactions from Dec 2009 to Dec 2011. Redistributed for non-commercial use;
we download it at run time rather than committing it.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW_URL = "https://raw.githubusercontent.com/allanvc/onlineretail2/master/data/onlineretail2.rda"
DATA_DIR = Path(os.environ.get("INVFORECAST_DATA", Path(__file__).resolve().parents[2] / "data"))

PRODUCT_CODE = r"^\d{5}[A-Za-z]?$"  # real products; drops POST, DOT, M, gift cards, fees


def download(dest: Path | None = None) -> Path:
    dest = dest or DATA_DIR / "onlineretail2.rda"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RAW_URL, dest)
    return dest


def load_transactions(path: Path | None = None) -> pd.DataFrame:
    import pyreadr

    df = next(iter(pyreadr.read_r(str(path or download())).values()))
    df = df.rename(columns={"InvoiceDate": "ts", "StockCode": "sku", "Quantity": "qty",
                            "Price": "price", "CustomerID": "customer", "Invoice": "invoice"})
    df["invoice"] = df["invoice"].astype(str)
    df["sku"] = df["sku"].astype(str).str.upper()
    return df[["invoice", "sku", "qty", "price", "customer", "ts"]]


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Keep real product sales; drop orders that were later cancelled in full.

    Cancellations are separate invoices prefixed with "C". Simply dropping them
    leaves the original order in place, which keeps one-off bulk orders (e.g. a
    single 80,995-unit order that was cancelled the same day) in the demand
    history. We remove a sale when the same customer cancels the same SKU and
    quantity at the same time or later.
    """
    df = df[df["sku"].str.match(PRODUCT_CODE)]
    cancels = df[df["invoice"].str.startswith("C")].copy()
    sales = df[~df["invoice"].str.startswith("C") & (df["qty"] > 0) & (df["price"] > 0)].copy()

    cancels = cancels.dropna(subset=["customer"])
    cancels["qty"] = -cancels["qty"]
    keys = ["customer", "sku", "qty"]
    sales["_row"] = np.arange(len(sales))
    m = sales.dropna(subset=["customer"]).merge(cancels[keys + ["ts"]], on=keys, suffixes=("", "_c"))
    cancelled_rows = m.loc[m["ts_c"] >= m["ts"], "_row"].unique()
    return sales[~sales["_row"].isin(cancelled_rows)].drop(columns="_row")


def weekly_panel(sales: pd.DataFrame, n_skus: int = 500) -> pd.DataFrame:
    """Dense SKU × week panel (zeros where nothing sold) for the top-n SKUs by volume.

    The last week in the file is partial and is dropped. Columns: sku, week, qty, price.
    """
    sales = sales.assign(week=sales["ts"].dt.to_period("W-SUN").dt.start_time)
    last_full = sales["week"].max() - pd.Timedelta(weeks=1)
    sales = sales[sales["week"] <= last_full]

    top = sales.groupby("sku")["qty"].sum().nlargest(n_skus).index
    sales = sales[sales["sku"].isin(top)]
    weeks = pd.date_range(sales["week"].min(), last_full, freq="W-MON")

    qty = sales.groupby(["sku", "week"])["qty"].sum()
    price = sales.groupby(["sku", "week"])["price"].median()
    idx = pd.MultiIndex.from_product([top, weeks], names=["sku", "week"])
    panel = pd.DataFrame({"qty": qty.reindex(idx, fill_value=0.0), "price": price.reindex(idx)})
    # Price is only observed in weeks with sales; carry the last known price forward
    # (never backward, which would leak a future price into earlier weeks).
    panel["price"] = panel.groupby(level="sku")["price"].ffill()
    return panel.reset_index()


def classify_demand(panel: pd.DataFrame) -> pd.Series:
    """Syntetos-Boylan demand classes from ADI (avg. inter-demand interval) and CV².

    smooth: ADI < 1.32 and CV² < 0.49; erratic: ADI < 1.32, CV² ≥ 0.49;
    intermittent: ADI ≥ 1.32, CV² < 0.49; lumpy: both above.
    """
    def one(q: pd.Series) -> str:
        nz = q[q > 0]
        if len(nz) < 2:
            return "lumpy"
        adi = len(q) / len(nz)
        cv2 = (nz.std(ddof=0) / nz.mean()) ** 2
        if adi < 1.32:
            return "smooth" if cv2 < 0.49 else "erratic"
        return "intermittent" if cv2 < 0.49 else "lumpy"

    return panel.groupby("sku")["qty"].apply(one).rename("demand_class")
