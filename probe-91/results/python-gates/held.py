"""Held worker output at Trace: a 256-column batch on a slow chain panel, 4 threads; peak RSS of
the call and the lines written, against the same call at WARNING. usage: held.py <warn|trace>"""

import json
import logging
import os
import resource
import sys
import time

import numpy as np
import within

arm = sys.argv[1]
rng = np.random.default_rng(0)
workers, per, firms, k = 100_000, 5, 40_000, 256
worker = np.repeat(np.arange(workers), per)
firm = (
    (np.arange(workers) * firms // workers)[worker] + (rng.random(workers * per) < 0.02)
) % firms
categories = np.asfortranarray(
    np.stack([worker, firm, rng.integers(0, 10, workers * per)], axis=1).astype(
        np.uint32
    )
)
y = np.asfortranarray(rng.standard_normal((workers * per, k)))
lines = 0
if arm == "trace":

    class Count(logging.Handler):
        def emit(self, record):
            global lines
            lines += 1

    logging.getLogger("within").addHandler(Count())
    logging.getLogger("within").setLevel(5)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = time.perf_counter()
r = within.solve_batch(categories, y, threads=4)
wall = time.perf_counter() - t
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(
    json.dumps(
        {
            "arm": arm,
            "wall_s": wall,
            "call_mb": (peak - before) / 2**20,
            "peak_mb": peak / 2**20,
            "lines": lines,
            "iterations_total": int(np.sum(r.iterations)),
            "load": os.getloadavg()[0],
        }
    )
)
