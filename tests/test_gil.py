"""Heavy calls let other Python threads run."""

from __future__ import annotations

import pickle
import threading
import time

import numpy as np

from conftest import as_solver_categories, generate_synthetic_data
from within import Design, Effect, PreconditionerConfig, Solver


def ticks_during(call) -> int:
    """How often a background thread that sleeps 0.5 ms at a time ran during ``call``."""
    ticks = 0
    done = threading.Event()

    def sample():
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            time.sleep(0.0005)

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        before = ticks
        call()
        return ticks - before
    finally:
        done.set()
        thread.join()


def test_pickling_a_preconditioner_lets_other_threads_run() -> None:
    cats, _, _ = generate_synthetic_data([48_000, 16_000, 4_000], 240_000, seed=0)
    built = Solver(
        as_solver_categories(cats), preconditioner=PreconditionerConfig.Additive()
    ).preconditioner
    payload = pickle.dumps(built)
    # A call that holds the GIL throughout lets the thread run about once, as it returns.
    assert ticks_during(lambda: pickle.dumps(built)) >= 5
    assert ticks_during(lambda: pickle.loads(payload)) >= 5


def test_copying_a_design_lets_other_threads_run() -> None:
    n = 1_000_000
    slope = np.arange(n, dtype=np.float64)
    design = Design([Effect(np.zeros(n, dtype=np.uint32), True, [slope] * 16)])
    # Copying 128 MB takes only about 10 ms, so a busy machine fits few ticks; a held GIL, one.
    assert ticks_during(lambda: Design(design)) >= 3
