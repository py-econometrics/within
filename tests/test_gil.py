"""Heavy calls let other Python threads run."""

from __future__ import annotations

import pickle
import sys
import threading
import time

import numpy as np

from conftest import as_solver_categories, generate_synthetic_data
from within import Design, Effect, PreconditionerConfig, Solver


def lets_others_run(call) -> bool:
    """Whether a background thread that sleeps 0.5 ms at a time ran 3 times in one of 20 ``call``s."""
    ticks = 0
    done = threading.Event()

    def sample():
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            time.sleep(0.0005)

    def ticks_during_call() -> int:
        before = ticks
        call()
        return ticks - before

    thread = threading.Thread(target=sample)
    interval = sys.getswitchinterval()
    thread.start()
    try:
        # The interpreter never takes the GIL back, so the thread runs only where the call releases
        # it: never if held throughout, about once if released only briefly.
        sys.setswitchinterval(1000)
        # A busy machine may fit fewer ticks in one 10 ms call.
        return any(ticks_during_call() >= 3 for _ in range(20))
    finally:
        sys.setswitchinterval(interval)
        done.set()
        thread.join()


def test_pickling_a_preconditioner_lets_other_threads_run() -> None:
    cats, _, _ = generate_synthetic_data([48_000, 16_000, 4_000], 240_000, seed=0)
    built = Solver(
        as_solver_categories(cats), preconditioner=PreconditionerConfig.Additive()
    ).preconditioner
    payload = pickle.dumps(built)
    assert lets_others_run(lambda: pickle.dumps(built))
    assert lets_others_run(lambda: pickle.loads(payload))


def test_copying_a_design_lets_other_threads_run() -> None:
    n = 1_000_000
    slope = np.arange(n, dtype=np.float64)
    design = Design([Effect(np.zeros(n, dtype=np.uint32), True, [slope] * 16)])
    assert lets_others_run(lambda: Design(design))
