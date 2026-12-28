"""What a small call costs, read so that a busy machine does not blur it: instructions per call, and
the fastest call. py_calls.py <rows> <columns> <arm>; one thread, a JSON line.
The arms `control` and `history` pass each call a new `Control`, the second one with a history."""

import json
import os
import sys
import time

import within
from py_time import instructions, problem

rows, columns, arm = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
categories, y = problem(rows, columns)
solver = within.Solver(categories, threads=1)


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
    if arm not in ("control", "history"):
        return {}
    return {
        "control": within.Control(**({"history": True} if arm == "history" else {}))
    }


record["solver"] = cost(lambda: solver.solve_batch(y, threads=1, **more()))
record["oneshot"] = cost(lambda: within.solve_batch(categories, y, threads=1, **more()))
print(json.dumps(record | {"load": os.getloadavg()[0]}))
