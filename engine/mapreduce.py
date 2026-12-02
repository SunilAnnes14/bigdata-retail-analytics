"""
A tiny MapReduce engine (the same programming model used by Hadoop / Spark).

    partitions ──► MAP (in parallel, one task per partition, on all CPU cores)
               ──► partial results (local "combiner" aggregates)
               ──► SHUFFLE + REDUCE (merge partials by key into final answers)

Each map task only ever sees ONE partition, so the dataset never has to fit in
a single task's memory, and adding more CPU cores (or machines) scales it out.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def _warm_up(_):
    """Start a worker and load its libraries (like a cluster's executors being up before a job)."""
    import pandas  # noqa: F401
    time.sleep(0.05)  # keep this worker busy so every worker in the pool gets started
    return os.getpid()


def run_job(partitions, mapper, reducer, workers=None, on_progress=None):
    """Run mapper over every partition in parallel, then reduce the partials."""
    workers = workers or os.cpu_count() or 1
    partials = []
    startup = 0.0

    if workers == 1:  # serial baseline (useful for speed-up comparison)
        t0 = time.perf_counter()
        for i, part in enumerate(partitions, 1):
            partials.append(mapper(part))
            if on_progress:
                on_progress(i, len(partitions))
    else:
        ts = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_warm_up, range(workers)))
            startup = time.perf_counter() - ts
            t0 = time.perf_counter()
            futures = [pool.submit(mapper, part) for part in partitions]
            for i, fut in enumerate(as_completed(futures), 1):
                partials.append(fut.result())
                if on_progress:
                    on_progress(i, len(partitions))

    t_map = time.perf_counter() - t0
    result = reducer(partials)
    t_total = time.perf_counter() - t0
    return result, {
        "workers": workers,
        "worker_startup_seconds": round(startup, 3),
        "map_seconds": round(t_map, 3),
        "reduce_seconds": round(t_total - t_map, 3),
        "total_seconds": round(t_total, 3),
    }
