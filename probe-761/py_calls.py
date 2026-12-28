"""What a small call costs, read so that a busy machine does not blur it: instructions per call, and
the fastest call. py_calls.py <rows> <columns> <arm>; one thread, a JSON line.
The arm `control` passes each call a new `Control`."""

import ctypes
import json
import os
import sys
import time

import within
from py_time import problem

rows, columns, arm = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
categories, y = problem(rows, columns)
solver = within.Solver(categories, threads=1)
libc = ctypes.CDLL(None)


def instructions():
    # rusage_info_v4: a uuid, then 64-bit counts; `ri_instructions` is the 30th.
    info = (ctypes.c_uint64 * 66)()
    assert libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) == 0
    return info[2 + 29]


def cost(call):
    n = max(50, 2_000_000 // (rows * columns))
    for _ in range(10):
        call()
    fastest, before = float("inf"), instructions()
    for _ in range(n):
        t = time.perf_counter_ns()
        call()
        fastest = min(fastest, time.perf_counter_ns() - t)
    return {"instructions": (instructions() - before) / n, "fastest_us": fastest / 1e3}


record = {"rows": rows, "columns": columns, "arm": arm}


def more():
    return {"control": within.Control()} if arm == "control" else {}


record["solver"] = cost(lambda: solver.solve_batch(y, threads=1, **more()))
record["oneshot"] = cost(lambda: within.solve_batch(categories, y, threads=1, **more()))
print(json.dumps(record | {"load": os.getloadavg()[0]}))
