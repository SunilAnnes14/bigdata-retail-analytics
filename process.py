"""
Step 2+3 - PROCESSING & STORAGE
Runs the MapReduce job over all partitions in parallel and stores the
aggregated results (the "serving layer") in results/ for the dashboard.

Usage:
    python process.py                 # use all CPU cores
    python process.py --workers 4
    python process.py --benchmark     # also run serially (1 worker) to measure speed-up
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from engine.jobs import map_partition, reduce_partials
from engine.mapreduce import run_job

BASE = Path(__file__).parent
RAW = BASE / "data" / "raw"
RES = BASE / "results"


def association_rules(item_orders, pairs, n_orders, min_pair_orders=20):
    """Support / confidence / lift for A -> B from the pair counts."""
    cnt = item_orders.set_index("product_name")["orders"]
    pairs = pairs[pairs["orders"] >= min_pair_orders]
    fwd = pairs.rename(columns={"item_a": "antecedent", "item_b": "consequent"})
    rev = pairs.rename(columns={"item_b": "antecedent", "item_a": "consequent"})
    rules = pd.concat([fwd, rev], ignore_index=True)
    rules["support"] = rules["orders"] / n_orders
    rules["confidence"] = rules["orders"] / rules["antecedent"].map(cnt)
    rules["lift"] = rules["confidence"] / (rules["consequent"].map(cnt) / n_orders)
    return rules.sort_values("lift", ascending=False).reset_index(drop=True)


def progress(i, n):
    print(f"\r[map] {i}/{n} partitions done", end="" if i < n else "\n", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Run the MapReduce analytics pipeline")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--benchmark", action="store_true", help="also run with 1 worker to compare")
    args = ap.parse_args()

    parts = sorted(str(p) for p in RAW.glob("part-*.csv"))
    if not parts:
        raise SystemExit("No partitions found. Run:  python generate_data.py")
    print(f"[pipeline] {len(parts)} partitions, {args.workers} workers")

    bench = None
    if args.benchmark and args.workers > 1:
        print("[benchmark] serial run (1 worker) ...")
        _, serial = run_job(parts, map_partition, reduce_partials, workers=1, on_progress=progress)
        bench = {"serial_seconds": serial["total_seconds"]}

    result, timing = run_job(parts, map_partition, reduce_partials, workers=args.workers, on_progress=progress)
    if bench:
        bench["parallel_seconds"] = timing["total_seconds"]
        bench["speedup"] = round(bench["serial_seconds"] / timing["total_seconds"], 2)

    stats = result.pop("_stats")
    n_orders = sum(s["orders"] for s in stats)
    result["rules"] = association_rules(result["item_orders"], result["pairs"], n_orders)

    RES.mkdir(exist_ok=True)
    for name, df in result.items():
        df.to_csv(RES / f"{name}.csv", index=False)

    rows = sum(s["rows"] for s in stats)
    summary = {
        **timing,
        "partitions": len(parts),
        "rows": rows,
        "orders": n_orders,
        "bytes": sum(s["bytes"] for s in stats),
        "rows_per_second": round(rows / timing["total_seconds"]),
        "cpu_seconds_in_mappers": round(sum(s["seconds"] for s in stats), 3),
        "distinct_workers": len({s["worker_pid"] for s in stats}),
        "benchmark": bench,
        "per_partition": stats,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (RES / "pipeline_stats.json").write_text(json.dumps(summary, indent=2))
    print(f"[pipeline] processed {rows:,} rows / {n_orders:,} orders in {timing['total_seconds']}s "
          f"({summary['rows_per_second']:,} rows/s)")
    if bench:
        print(f"[benchmark] serial {bench['serial_seconds']}s vs parallel {bench['parallel_seconds']}s "
              f"-> {bench['speedup']}x speed-up")
    print(f"[pipeline] results saved to {RES}")


if __name__ == "__main__":
    main()
