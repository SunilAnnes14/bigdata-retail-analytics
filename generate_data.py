"""
Step 1 - DATA INGESTION
Generates a large synthetic e-commerce transaction dataset (default ~1 million
line items) and stores it as multiple partition files, the same way HDFS splits
a big file into blocks. Every partition holds complete orders, so each one can
be processed independently by a mapper.

Usage:
    python generate_data.py                       # ~520k orders, ~1M rows, 16 partitions
    python generate_data.py --orders 2000000 --partitions 32   # scale up
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
RAW = BASE / "data" / "raw"

CATALOG = {
    "Electronics": [("Smartphone", 18999), ("Laptop", 54999), ("Wireless Earbuds", 2499),
                    ("Smartwatch", 4999), ("Power Bank", 1299), ("Bluetooth Speaker", 1999),
                    ("Phone Case", 399), ("USB-C Charger", 899), ("Wireless Mouse", 599)],
    "Fashion": [("T-Shirt", 499), ("Jeans", 1299), ("Sneakers", 2999), ("Jacket", 2499),
                ("Kurta", 899), ("Saree", 1999), ("Socks Pack", 299), ("Sunglasses", 799)],
    "Home & Kitchen": [("Mixer Grinder", 3499), ("Non-stick Pan", 899), ("Dinner Set", 1599),
                       ("Bedsheet", 699), ("LED Bulb Pack", 399), ("Water Bottle", 299),
                       ("Pressure Cooker", 1799), ("Wall Clock", 549)],
    "Grocery": [("Basmati Rice 5kg", 649), ("Cooking Oil 1L", 189), ("Tea 500g", 249),
                ("Coffee 200g", 399), ("Biscuits Pack", 99), ("Atta 10kg", 449),
                ("Dry Fruits 500g", 699), ("Spices Combo", 299)],
    "Beauty": [("Face Wash", 199), ("Shampoo", 349), ("Moisturizer", 299), ("Perfume", 999),
               ("Lipstick", 449), ("Hair Oil", 179)],
    "Books": [("Fiction Novel", 299), ("Exam Guide", 499), ("Comics", 199),
              ("Self-help Book", 349), ("Notebook Pack", 149)],
    "Sports": [("Yoga Mat", 699), ("Cricket Bat", 1499), ("Football", 599), ("Dumbbells", 1199),
               ("Cycling Gloves", 399), ("Sports Shoes", 2499)],
    "Toys": [("Building Blocks", 899), ("Remote Car", 1299), ("Puzzle", 349),
             ("Soft Toy", 499), ("Board Game", 799)],
}

# Products that are often bought together (hidden pattern for Market Basket Analysis to discover)
AFFINITY = [
    ("Smartphone", "Phone Case"), ("Smartphone", "Wireless Earbuds"), ("Smartphone", "Power Bank"),
    ("Laptop", "Wireless Mouse"), ("Laptop", "USB-C Charger"), ("Jeans", "T-Shirt"),
    ("Sneakers", "Socks Pack"), ("Tea 500g", "Biscuits Pack"), ("Coffee 200g", "Biscuits Pack"),
    ("Basmati Rice 5kg", "Cooking Oil 1L"), ("Atta 10kg", "Cooking Oil 1L"), ("Atta 10kg", "Spices Combo"),
    ("Face Wash", "Moisturizer"), ("Shampoo", "Hair Oil"), ("Yoga Mat", "Water Bottle"),
    ("Dumbbells", "Yoga Mat"), ("Exam Guide", "Notebook Pack"), ("Non-stick Pan", "Pressure Cooker"),
    ("Cricket Bat", "Sports Shoes"), ("Board Game", "Puzzle"),
]

CITIES = {  # city: (region, share of customers)
    "Delhi": ("North", .11), "Jaipur": ("North", .04), "Lucknow": ("North", .04), "Chandigarh": ("North", .03),
    "Mumbai": ("West", .12), "Pune": ("West", .06), "Ahmedabad": ("West", .05),
    "Bengaluru": ("South", .12), "Hyderabad": ("South", .08), "Chennai": ("South", .07), "Kochi": ("South", .03),
    "Kolkata": ("East", .06), "Bhubaneswar": ("East", .02), "Patna": ("East", .02),
    "Bhopal": ("Central", .02), "Indore": ("Central", .02), "Nagpur": ("Central", .02),
    "Guwahati": ("North-East", .01),
}
PAYMENTS = {"UPI": .45, "Credit/Debit Card": .22, "Cash on Delivery": .18, "Net Banking": .08, "Wallet": .07}
DEVICES = {"Mobile App": .58, "Mobile Web": .22, "Desktop": .20}

START = np.datetime64("2024-01-01")
DAYS = 731  # 2024 (leap year) + 2025
SEASON = {1: .90, 2: .85, 3: .95, 4: .95, 5: 1.0, 6: .95, 7: 1.0, 8: 1.05, 9: 1.05, 10: 1.35, 11: 1.45, 12: 1.25}
SALE_DAYS = {("2024-10-01", "2024-10-05"): 2.2, ("2025-09-23", "2025-09-27"): 2.4,
             ("2024-11-29", "2024-11-29"): 1.8, ("2025-11-28", "2025-11-28"): 1.9}
HOURS = np.array([1, .6, .4, .3, .3, .5, 1, 2, 3, 4, 4.5, 5, 6, 6, 5, 4.5, 4.5, 5, 6, 7.5, 8.5, 8.5, 6, 3])


def build_products(rng):
    rows = []
    for cat, items in CATALOG.items():
        for name, price in items:
            rows.append((f"P{len(rows) + 1:03d}", name, cat, price))
    prod = pd.DataFrame(rows, columns=["product_id", "product_name", "category", "base_price"])
    pop = rng.lognormal(0, 0.6, len(prod)) / np.sqrt(prod.base_price / 500)  # cheaper -> sells more
    prod["weight"] = pop / pop.sum()
    return prod


def day_weights(rng):
    d = np.arange(DAYS)
    dates = START + d.astype("timedelta64[D]")
    month = dates.astype("datetime64[M]").astype(int) % 12 + 1
    weekday = (dates.astype("int64") + 3) % 7  # 1970-01-01 was a Thursday; Monday = 0
    w = (1 + 0.35 * d / DAYS) * np.vectorize(SEASON.get)(month) * np.where(weekday >= 5, 1.18, 1.0)
    w *= rng.normal(1, 0.06, DAYS).clip(0.7)
    for (a, b), mult in SALE_DAYS.items():
        w[(dates >= np.datetime64(a)) & (dates <= np.datetime64(b))] *= mult
    return w / w.sum(), month


def generate(n_orders, n_parts, seed):
    rng = np.random.default_rng(seed)
    prod = build_products(rng)
    P = len(prod)
    dw, month_of_day = day_weights(rng)
    cdf = np.concatenate([[0.0], np.cumsum(dw)])

    # ---- customers: home city, activity level, active window (some churn, some loyal)
    n_cust = max(1000, n_orders // 10)
    city_names = np.array(list(CITIES))
    city_p = np.array([v[1] for v in CITIES.values()])
    cust_city = rng.choice(city_names, n_cust, p=city_p / city_p.sum())
    start = rng.integers(0, int(DAYS * 0.8), n_cust)
    end = np.minimum(start + rng.exponential(DAYS * 0.6, n_cust).astype(int) + 30, DAYS - 1)
    loyal = rng.random(n_cust) < 0.25
    start[loyal], end[loyal] = 0, DAYS - 1
    cw = rng.lognormal(0, 1.0, n_cust) * (end - start + 1)
    cw /= cw.sum()

    # ---- orders
    cust = rng.choice(n_cust, n_orders, p=cw)
    lo, hi = cdf[start[cust]], cdf[end[cust] + 1]
    day = np.clip(np.searchsorted(cdf, lo + rng.random(n_orders) * (hi - lo), side="right") - 1, 0, DAYS - 1)
    hour = rng.choice(24, n_orders, p=HOURS / HOURS.sum())
    secs = day * 86400 + hour * 3600 + rng.integers(0, 3600, n_orders)
    order = np.argsort(secs, kind="stable")
    cust, day, secs = cust[order], day[order], secs[order]
    ts = START.astype("datetime64[s]") + secs.astype("timedelta64[s]")
    pay = rng.choice(list(PAYMENTS), n_orders, p=list(PAYMENTS.values()))
    dev = rng.choice(list(DEVICES), n_orders, p=list(DEVICES.values()))

    # ---- line items with "bought together" affinity
    n_items = rng.choice([1, 2, 3, 4], n_orders, p=[.45, .32, .16, .07])
    name_to_idx = {n: i for i, n in enumerate(prod.product_name)}
    partners = [[] for _ in range(P)]
    for a, b in AFFINITY:
        partners[name_to_idx[a]].append(name_to_idx[b])
        partners[name_to_idx[b]].append(name_to_idx[a])
    cnt = np.array([len(p) for p in partners])
    pmat = np.full((P, max(cnt)), -1)
    for i, p in enumerate(partners):
        pmat[i, :len(p)] = p
    items = np.full((n_orders, 4), -1)
    items[:, 0] = rng.choice(P, n_orders, p=prod.weight.values)
    for k in range(1, 4):
        act = n_items > k
        m = act.sum()
        prev = items[act, k - 1]
        use = (cnt[prev] > 0) & (rng.random(m) < 0.55)
        pick = pmat[prev, (rng.random(m) * np.maximum(cnt[prev], 1)).astype(int)]
        items[act, k] = np.where(use, pick, rng.choice(P, m, p=prod.weight.values))

    offsets = np.concatenate([[0], np.cumsum(n_items)])
    oidx = np.repeat(np.arange(n_orders), n_items)
    line = np.arange(len(oidx)) - offsets[oidx] + 1
    pidx = items[oidx, line - 1]
    cat = prod.category.values[pidx]
    qty = 1 + (rng.random(len(pidx)) < 0.12) + ((np.isin(cat, ["Grocery", "Beauty"])) & (rng.random(len(pidx)) < 0.3))
    price = np.round(prod.base_price.values[pidx] * rng.normal(1, 0.03, len(pidx)))
    festive = np.isin(month_of_day[day[oidx]], [10, 11])
    disc = np.where(festive,
                    rng.choice([0, 5, 10, 15, 20, 30], len(pidx), p=[.25, .2, .2, .15, .12, .08]),
                    rng.choice([0, 5, 10, 15, 20, 30], len(pidx), p=[.55, .2, .12, .07, .04, .02]))
    cities = cust_city[cust][oidx]

    df = pd.DataFrame({
        "order_id": np.char.add("ORD", np.char.zfill((oidx + 1).astype(str), 8)),
        "line_no": line,
        "order_ts": ts[oidx],
        "customer_id": np.char.add("CUST", np.char.zfill((cust[oidx] + 1).astype(str), 6)),
        "product_id": prod.product_id.values[pidx],
        "product_name": prod.product_name.values[pidx],
        "category": cat,
        "unit_price": price,
        "quantity": qty,
        "discount_pct": disc,
        "amount": np.round(price * qty * (1 - disc / 100), 2),
        "city": cities,
        "region": pd.Series(cities).map({c: v[0] for c, v in CITIES.items()}).values,
        "payment_method": pay[oidx],
        "device": dev[oidx],
    })
    cuts = offsets[np.linspace(0, n_orders, n_parts + 1).astype(int)]
    return df, cuts, prod


def main():
    ap = argparse.ArgumentParser(description="Generate partitioned e-commerce big data")
    ap.add_argument("--orders", type=int, default=520_000, help="number of orders (~1.9 rows per order)")
    ap.add_argument("--partitions", type=int, default=16, help="number of partition files (like HDFS blocks)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[ingest] generating {args.orders:,} orders ...")
    df, cuts, prod = generate(args.orders, args.partitions, args.seed)
    print(f"[ingest] {len(df):,} transaction rows created in {time.perf_counter() - t0:.1f}s")

    if RAW.exists():
        shutil.rmtree(RAW)
    RAW.mkdir(parents=True)
    for i in range(args.partitions):
        part = df.iloc[cuts[i]:cuts[i + 1]]
        part.to_csv(RAW / f"part-{i:05d}.csv", index=False)
        print(f"[ingest] wrote part-{i:05d}.csv  ({len(part):,} rows)")
    prod.drop(columns="weight").to_csv(BASE / "data" / "products.csv", index=False)
    size = sum(p.stat().st_size for p in RAW.glob("*.csv"))
    meta = {"orders": args.orders, "rows": len(df), "partitions": args.partitions, "seed": args.seed,
            "bytes": size, "generated_seconds": round(time.perf_counter() - t0, 2)}
    (BASE / "data" / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[ingest] done: {len(df):,} rows, {size / 1e6:.1f} MB in {args.partitions} partitions "
          f"({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
