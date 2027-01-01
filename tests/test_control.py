"""What stops, times and logs a call: ``Control`` and the ``within`` logger."""

import _thread
import logging
import threading

import numpy as np
import pytest

from conftest import as_solver_categories, generate_synthetic_data
from within import Control, LsmrOptions, PreconditionerConfig, Solver, solve


def _panel(rows: int):
    categories, _, y = generate_synthetic_data([rows // 8, rows // 40], rows)
    return as_solver_categories(categories), y


# Below and above the size from which a call runs beside the main thread.
@pytest.mark.parametrize("rows", [1_000, 40_000])
def test_a_timeout_stops_any_call(rows):
    categories, y = _panel(rows)
    solver = Solver(categories)
    spent = Control(timeout=0)
    for setup in (
        lambda: solve(categories, y, control=spent),
        lambda: Solver(categories, control=spent),
    ):
        with pytest.raises(TimeoutError):
            setup()
    stopped = solver.solve(y, control=spent)
    assert (stopped.stop, stopped.converged) == ("interrupted", False)
    assert stopped.iterations == 0
    assert solver.solve(y).converged


def test_ctrl_c_stops_a_long_call(caplog):
    # A chain, which the diagonal takes seconds to solve.
    rows = np.arange(40_000)
    chain = as_solver_categories([rows // 2, (rows + 1) // 2])
    y = np.random.default_rng(0).standard_normal(rows.size)
    solver = Solver(chain, preconditioner=PreconditionerConfig.Diagonal())
    with caplog.at_level(logging.INFO, "within"), pytest.raises(KeyboardInterrupt):
        threading.Timer(0.2, _thread.interrupt_main).start()
        solver.solve(y, LsmrOptions(maxiter=20_000))
    # Not only raised once the solve was done.
    assert "solve interrupted in" in caplog.text


def test_a_control_refuses_a_bad_timeout():
    with pytest.raises(ValueError, match="timeout"):
        Control(timeout=-1)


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


def test_a_control_keeps_the_history_it_is_asked_for():
    categories, y = _panel(1_000)
    control = Control(history=True)
    result = solve(categories, np.column_stack([y, y**2]), control=control)
    history = control.history
    for response, iterations in enumerate(result.iterations):
        own = history.response == response
        assert list(history.iteration[own]) == list(range(1, iterations + 1))
    # The effects explain `y` but not `y**2`, whose normal equations are still solved.
    assert history.backward_error[-1] < 1e-6 < history.relative_residual[-1]
    assert history.relative_residual[history.response == 0][-1] < 1e-6
    assert Control().history is None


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
