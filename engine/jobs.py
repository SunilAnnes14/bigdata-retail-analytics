"""
Step 2 - PROCESSING: the Map and Reduce functions for retail analytics.

One scan of each partition computes ALL analytics at once (multiple outputs per
map task), which is how real Big Data jobs avoid reading the data repeatedly.
"""
import os
import time
from pathlib import Path

import pandas as pd

# output name -> (group-by keys, how to merge partial values in the reducer)
REDUCE_SPEC = {
    "cube":         (["date", "category", "region"], {"revenue": "sum", "units": "sum"}),
    "orders_cube":  (["date", "region"], {"orders": "sum", "revenue": "sum", "units": "sum"}),
    "hour_weekday": (["weekday", "hour"], {"orders": "sum"}),
    "payment":      (["payment_method"], {"orders": "sum", "revenue": "sum"}),
    "device":       (["device"], {"orders": "sum", "revenue": "sum"}),
    "city":         (["region", "city"], {"orders": "sum", "revenue": "sum"}),
    "product":      (["product_id", "product_name", "category"],
                     {"revenue": "sum", "units": "sum", "orders": "sum", "discount_sum": "sum"}),
    "customer":     (["customer_id"], {"first_order": "min", "last_order": "max",
                                       "frequency": "sum", "monetary": "sum"}),
    "item_orders":  (["product_name"], {"orders": "sum"}),
    "pairs":        (["item_a", "item_b"], {"orders": "sum"}),
}


def map_partition(path):
    """MAP: read one partition, emit partial aggregates for every analytic."""
    t0 = time.perf_counter()
    df = pd.read_csv(path)
    df["order_ts"] = pd.to_datetime(df["order_ts"])
    df["date"] = df["order_ts"].dt.normalize()

    # order-level view (attributes from line 1, totals summed over all lines)
    o = df[df["line_no"] == 1].set_index("order_id")[
        ["customer_id", "order_ts", "date", "region", "city", "payment_method", "device"]].copy()
    totals = df.groupby("order_id").agg(revenue=("amount", "sum"), units=("quantity", "sum"))
    o = o.join(totals)
    o["orders"] = 1
    o["weekday"] = o["order_ts"].dt.dayofweek
    o["hour"] = o["order_ts"].dt.hour

    out = {
        "cube": df.groupby(["date", "category", "region"], as_index=False)
                  .agg(revenue=("amount", "sum"), units=("quantity", "sum")),
        "orders_cube": o.groupby(["date", "region"], as_index=False)[["orders", "revenue", "units"]].sum(),
        "hour_weekday": o.groupby(["weekday", "hour"], as_index=False)[["orders"]].sum(),
        "payment": o.groupby("payment_method", as_index=False)[["orders", "revenue"]].sum(),
        "device": o.groupby("device", as_index=False)[["orders", "revenue"]].sum(),
        "city": o.groupby(["region", "city"], as_index=False)[["orders", "revenue"]].sum(),
        "product": df.assign(orders=1, discount_sum=df["discount_pct"])
                     .groupby(["product_id", "product_name", "category"], as_index=False)
                     .agg(revenue=("amount", "sum"), units=("quantity", "sum"),
                          orders=("orders", "sum"), discount_sum=("discount_sum", "sum")),
        "customer": o.groupby("customer_id", as_index=False)
                     .agg(first_order=("date", "min"), last_order=("date", "max"),
                          frequency=("orders", "sum"), monetary=("revenue", "sum")),
    }

    # market basket: distinct products per order, then every product pair in the same order
    basket = df[["order_id", "product_name"]].drop_duplicates()
    out["item_orders"] = basket.groupby("product_name", as_index=False).size().rename(columns={"size": "orders"})
    sizes = basket.groupby("order_id")["product_name"].transform("size")
    multi = basket[sizes >= 2]
    pairs = multi.merge(multi, on="order_id", suffixes=("_a", "_b"))
    pairs = pairs[pairs["product_name_a"] < pairs["product_name_b"]]
    out["pairs"] = (pairs.groupby(["product_name_a", "product_name_b"], as_index=False).size()
                    .rename(columns={"product_name_a": "item_a", "product_name_b": "item_b", "size": "orders"}))

    out["_stats"] = {
        "partition": Path(path).name,
        "rows": int(len(df)),
        "orders": int(len(o)),
        "bytes": os.path.getsize(path),
        "seconds": round(time.perf_counter() - t0, 3),
        "worker_pid": os.getpid(),
    }
    return out


def reduce_partials(partials):
    """REDUCE: shuffle partials by key and merge them into final results."""
    result = {}
    for name, (keys, aggs) in REDUCE_SPEC.items():
        merged = pd.concat([p[name] for p in partials], ignore_index=True)
        result[name] = merged.groupby(keys, as_index=False).agg(aggs)
    result["_stats"] = sorted((p["_stats"] for p in partials), key=lambda s: s["partition"])
    return result
