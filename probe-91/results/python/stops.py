"""Python stop latency for inflight#91: `timeout=` and Ctrl-C (SIGINT) on a 10M-row within solve.

Each stop is raised at a uniform random point of the call; latency is the time from the
deadline (or the signal) to the exception reaching Python. One JSON line per stop.
"""

import json
import os
import random
import signal
import sys
import threading
import time

import numpy as np
import within

if os.environ.get("LEVEL"):
    # Verbose logging on during the stops: every line into a file.
    import logging

    handler = logging.FileHandler("/tmp/stops91.log", mode="w")
    logging.getLogger("within").addHandler(handler)
    logging.getLogger("within").setLevel(int(os.environ["LEVEL"]))

ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
STOPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
rng = np.random.default_rng(0)
workers = ROWS // 10
categories = np.asfortranarray(
    np.stack(
        [
            np.repeat(np.arange(workers), 10),
            np.tile(np.arange(10), workers),
            rng.integers(0, workers // 23, ROWS),
        ],
        axis=1,
    ).astype(np.uint32)
)
COLS = int(os.environ.get("COLS", "1"))
y = (
    rng.standard_normal(ROWS)
    if COLS == 1
    else np.asfortranarray(rng.standard_normal((ROWS, COLS)))
)
THREADS = int(os.environ.get("THREADS", "4"))
_solve = within.solve if COLS == 1 else within.solve_batch


def solve(c, y, **kw):
    return _solve(c, y, threads=THREADS, **kw)


t = time.perf_counter()
solve(categories, y)
full = time.perf_counter() - t
print(json.dumps({"full_s": full}), flush=True)
pick = random.Random(1)
for i in range(STOPS):
    at = pick.uniform(0.05, 0.95) * full
    # timeout=
    t = time.perf_counter()
    try:
        solve(categories, y, timeout=at)
        kind = "returned"
    except TimeoutError:
        kind = "timeout"
    end = time.perf_counter() - t
    print(
        json.dumps(
            {
                "how": "timeout",
                "at_s": at,
                "outcome": kind,
                "latency_ms": (end - at) * 1e3,
            }
        ),
        flush=True,
    )
    # Ctrl-C
    raised = []

    def fire(raised=raised):
        raised.append(time.perf_counter())
        os.kill(os.getpid(), signal.SIGINT)

    timer = threading.Timer(at, fire)
    t = time.perf_counter()
    timer.start()
    try:
        solve(categories, y)
        kind = "returned"
    except KeyboardInterrupt:
        kind = "interrupt"
    end = time.perf_counter()
    timer.join()
    late = kind == "returned"
    if late:  # the signal landed after the call; swallow it
        try:
            time.sleep(0.2)
        except KeyboardInterrupt:
            pass
    print(
        json.dumps(
            {
                "how": "sigint",
                "at_s": at,
                "outcome": kind,
                "latency_ms": (end - raised[0]) * 1e3 if raised and not late else None,
            }
        ),
        flush=True,
    )
