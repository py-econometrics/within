"""One timed Python call: py_time.py <rows> <columns> <threads> <arm>; a JSON line. arms: main and
none (no logger set), control and history (one, no logger; the second keeps a history), info, debug, trace (a handler writing to /dev/null), bars (INFO, a terminal's
bars drawn into /dev/null)."""

import ctypes
import hashlib
import json
import logging
import os
import sys
import time

import numpy as np
import within


def problem(rows, columns):
    rng = np.random.default_rng(0)
    workers, years = rows // 10, 10
    firms = workers // 23
    i = np.arange(rows)
    categories = np.stack([i // years, i % firms, i % years], axis=1).astype(np.uint32)
    y = rng.uniform(-1, 1, (rows, columns))
    return np.asfortranarray(categories), np.asfortranarray(y)


def instructions():
    # rusage_info_v4: a uuid, then 64-bit counts; `ri_instructions` is the 30th.
    info = (ctypes.c_uint64 * 66)()
    done = ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ctypes.byref(info))
    assert done == 0
    return info[2 + 29]


def hear(arm):
    sink = open(os.devnull, "w")  # noqa: SIM115 (lives with the process)
    logger = logging.getLogger("within")
    logger.addHandler(logging.StreamHandler(sink))
    logger.setLevel({"debug": 10, "trace": 5}.get(arm, 20))
    logger.propagate = False
    if arm == "bars":
        import tqdm.auto  # noqa: F401 (47 ms of a process's first call)

        sys.stderr = sink
        sys.stderr.isatty = lambda: True


if __name__ == "__main__":
    rows, columns, threads, arm = (*map(int, sys.argv[1:4]), sys.argv[4])
    categories, y = problem(rows, columns)
    more = {}
    if arm == "control":
        more = {"control": within.Control()}
    elif arm == "history":
        more = {"control": within.Control(history=True)}
    elif arm not in ("main", "none"):
        hear(arm)
    load = os.getloadavg()[0]
    before, t = instructions(), time.perf_counter()
    r = within.solve_batch(categories, y, threads=threads, **more)
    wall, spent = time.perf_counter() - t, instructions() - before
    bits = (
        np.ascontiguousarray(r.x).tobytes() + np.ascontiguousarray(r.demeaned).tobytes()
    )
    record = {
        "rows": rows,
        "columns": columns,
        "threads": threads,
        "arm": arm,
        "wall_s": wall,
        "instructions": spent,
    }
    record |= {"checksum": hashlib.sha256(bits).hexdigest()[:16], "load": load}
    print(json.dumps(record))
