"""What stops, times and logs a call: ``Control`` and the ``within`` logger."""

import _thread
import logging
import threading

import numpy as np
import pytest

from within import Control, LsmrOptions, Solver, solve


def _panel(rows: int):
    rng = np.random.default_rng(0)
    levels = [np.arange(rows) // 8, rng.integers(0, rows // 40, rows)]
    categories = np.asfortranarray(np.stack(levels, axis=1).astype(np.uint32))
    return categories, rng.standard_normal(rows)


# Below and above the size from which a call runs beside the main thread.
@pytest.mark.parametrize("rows", [1_000, 40_000])
def test_a_timeout_stops_any_call(rows):
    categories, y = _panel(rows)
    solver = Solver(categories)
    spent = Control(timeout=0)
    for call in (
        lambda: solve(categories, y, control=spent),
        lambda: Solver(categories, control=spent),
        lambda: solver.solve(y, control=spent),
    ):
        with pytest.raises(TimeoutError):
            call()
    assert solver.solve(y).converged


def test_ctrl_c_stops_a_long_call():
    categories, y = _panel(40_000)
    endless = LsmrOptions(tol=1e-300, maxiter=10**9)
    threading.Timer(0.2, _thread.interrupt_main).start()
    with pytest.raises(KeyboardInterrupt):
        while True:
            solve(categories, y, options=endless)


@pytest.mark.parametrize("timeout", [-1.0, float("nan")])
def test_a_control_refuses_a_bad_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        Control(timeout=timeout)


def test_a_control_sums_the_times_of_its_calls():
    categories, y = _panel(40_000)
    control = Control()
    solver = Solver(categories, control=control)
    built = control.timings
    assert 0 < built.preconditioner < built.setup
    assert built.solve == built.lsmr == 0
    solver.solve(y, control=control)
    once = control.timings
    assert once.setup == built.setup
    assert 0 < once.lsmr < once.solve
    solver.solve(y, control=control)
    assert control.timings.solve > once.solve
    assert repr(once).startswith(f"Timings(setup={once.setup}, ")


def test_the_log_shows_the_parts_and_leaves_the_results_alone(caplog):
    categories, y = _panel(1_000)
    quiet = solve(categories, y)
    assert not caplog.records
    with caplog.at_level(logging.INFO, logger="within"):
        logged = solve(categories, y)
    np.testing.assert_array_equal(logged.x, quiet.x)
    for part in ("setup", "preconditioner", "solve", "lsmr"):
        assert f"{part} done in" in caplog.text
    assert "1 of 1 responses converged" in caplog.text


def test_responses_that_do_not_converge_are_a_warning(caplog):
    categories, y = _panel(1_000)
    solve(categories, y, options=LsmrOptions(maxiter=1))
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert "0 of 1 responses converged" in record.getMessage()
