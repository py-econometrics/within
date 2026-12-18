"""One timed within call under one logging arm; prints a JSON line: wall, setup, solve, peak RSS, checksum.

usage: one.py <workload> <arm>; workloads random10M-1, random10M-8, chain5M-1; arms warn, info,
debug, trace (a StreamHandler into a file), bars (INFO, a terminal's bars drawn into /dev/null).
"""

import hashlib
import json
import logging
import os
import resource
import sys
import time

import numpy as np
import within

workload, arm = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
if workload.startswith("random"):
    rows = 10_000_000
    w = rows // 10
    columns = [
        np.repeat(np.arange(w), 10),
        np.tile(np.arange(10), w),
        rng.integers(0, w // 23, rows),
    ]
    threads = 4
else:
    workers, per, firms = 1_000_000, 5, 400_000
    worker = np.repeat(np.arange(workers), per)
    firm = (
        (np.arange(workers) * firms // workers)[worker]
        + (rng.random(workers * per) < 0.02)
    ) % firms
    columns = [worker, firm, rng.integers(0, 10, workers * per)]
    rows, threads = workers * per, 1
categories = np.asfortranarray(np.stack(columns, axis=1).astype(np.uint32))
k = int(workload.split("-")[1])
y = (
    rng.standard_normal(rows)
    if k == 1
    else np.asfortranarray(rng.standard_normal((rows, k)))
)

logger = logging.getLogger("within")
if arm != "warn":
    level = {
        "info": logging.INFO,
        "bars": logging.INFO,
        "bars-warm": logging.INFO,
        "debug": logging.DEBUG,
        "trace": 5,
    }[arm]
    handler = logging.StreamHandler(
        open(os.devnull, "w")  # noqa: SIM115 (lives with the process)
        if arm.startswith("bars")
        else open("/tmp/gates91.log", "w")  # noqa: SIM115 (lives with the process)
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
if arm in ("bars", "bars-warm"):
    if arm == "bars-warm":
        # A session's later calls: tqdm already imported (47 ms in a fresh process).
        import tqdm.auto  # noqa: F401
    sys.stderr = open(os.devnull, "w")  # noqa: SIM115 (lives with the process)
    sys.stderr.isatty = lambda: True

before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = time.perf_counter()
r = (within.solve if k == 1 else within.solve_batch)(categories, y, threads=threads)
wall = time.perf_counter() - t
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
digest = hashlib.sha256(
    np.ascontiguousarray(r.x).tobytes() + np.ascontiguousarray(r.demeaned).tobytes()
).hexdigest()[:16]
print(
    json.dumps(
        {
            "workload": workload,
            "arm": arm,
            "wall_s": wall,
            "setup_s": r.time_setup,
            "solve_s": r.time_solve,
            "peak_mb": peak / 2**20,
            "call_mb": (peak - before) / 2**20,
            "checksum": digest,
            "load": os.getloadavg()[0],
        }
    )
)
