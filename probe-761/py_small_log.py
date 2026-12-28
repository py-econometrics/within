"""The fastest solver call, in µs, by log level: py_small_log.py <rows> <columns> <main|none|info|debug>."""

import sys
import time

import within
from py_time import problem, hear

rows, cols, arm = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
c, y = problem(rows, cols)
s = within.Solver(c, threads=1)
if arm in ("info", "debug"):
    hear(arm)
best = 1e9
for _ in range(1500 if rows < 5000 else 300):
    t = time.perf_counter_ns()
    s.solve_batch(y, threads=1)
    best = min(best, time.perf_counter_ns() - t)
print(best / 1e3)
