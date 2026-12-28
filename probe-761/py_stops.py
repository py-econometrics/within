"""Stops from Python at random times: py_stops.py <rows> <columns> <threads> <stops>; the time from
the deadline, or from Ctrl-C's signal, to the exception. Then the same solver solves again."""

import os
import random
import signal
import sys
import threading
import time
from statistics import median

import within
from py_time import problem

rows, columns, threads, stops = map(int, sys.argv[1:])
categories, y = problem(rows, columns)
random.seed(761)


def call(timeout=None):
    control = within.Control(timeout=timeout)
    return within.solve_batch(categories, y, threads=threads, control=control)


t = time.perf_counter()
first = call()
length = time.perf_counter() - t


def deadline(at):
    t = time.perf_counter()
    try:
        call(timeout=at)
    except TimeoutError:
        return time.perf_counter() - t - at


def ctrl_c(at):
    raised = []

    def interrupt():
        raised.append(time.perf_counter())
        os.kill(os.getpid(), signal.SIGINT)

    timer = threading.Timer(at, interrupt)
    try:
        timer.start()
        call()
        timer.cancel()
        # One raised as the call returned lands here.
        time.sleep(0.05)
    except KeyboardInterrupt:
        return time.perf_counter() - raised[0]


for name, stop in (("timeout", deadline), ("Ctrl-C", ctrl_c)):
    times = [length * (i + random.random()) / stops for i in range(stops)]
    waits = [1e3 * w for w in map(stop, times) if w is not None]
    print(
        f"| {rows} | {columns} | {threads} | {name} | {length:.2f} | {len(waits)} | "
        f"{median(waits):.1f} | {max(waits):.1f} | {os.getloadavg()[0]:.0f} |",
        flush=True,
    )
again = call()
print(
    "solves again, same bits:",
    (again.x == first.x).all() and (again.demeaned == first.demeaned).all(),
)
