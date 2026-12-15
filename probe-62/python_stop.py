"""Prototype for inflight#62: within-py's one-shot solve stopped by Ctrl-C or by timeout=.
usage: python_stop.py <mode> <rows> <threads> [at_s]; mode `time`, `sigint` (SIGINT at_s after the
call starts) or `timeout` (timeout=at_s). One JSON line: the time from the signal or deadline to
the exception, and the exception's type."""

import json
import os
import signal
import sys
import threading
import time

import numpy as np

from within import _within

mode, rows, threads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
at = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
i = np.arange(rows)
firms = max(rows // 10 // 23, 1)
cats = np.asfortranarray(
    np.stack([i // 10, i % 10, i % firms], axis=1).astype(np.uint32)
)
y = np.random.default_rng(42).uniform(-1, 1, rows)
out = {"mode": mode, "rows": rows, "threads": threads, "at_s": at}
start = time.perf_counter()
fired = {}
if mode == "sigint":

    def fire():
        fired["t"] = time.perf_counter()
        os.kill(os.getpid(), signal.SIGINT)

    threading.Timer(at, fire).start()
try:
    r = _within.solve(
        cats, y, threads=threads, timeout=at if mode == "timeout" else None
    )
    out.update(raised=None, iterations=r.iterations)
except BaseException as e:  # KeyboardInterrupt or TimeoutError
    out["raised"] = type(e).__name__
end = time.perf_counter()
out["total_s"] = round(end - start, 4)
if out["raised"]:
    t0 = fired.get("t", start + at)
    out["latency_ms"] = round((end - t0) * 1e3, 2)
print(json.dumps(out))
