"""within's log through Python `logging`, and the `Control` that stops and times a call."""

from __future__ import annotations

import dataclasses
import logging
import time

import numpy as np
import pytest

import within


def _problem(n: int = 9) -> tuple[np.ndarray, np.ndarray]:
    categories = np.asfortranarray(
        np.array(
            [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [2, 1], [3, 2], [0, 2], [3, 0]],
            dtype=np.uint32,
        )
    )
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 7.0, 0.5, 4.5])
    return categories, y


def _big(rows: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    workers = rows // 10
    categories = np.asfortranarray(
        np.stack(
            [
                np.repeat(np.arange(workers), 10),
                np.tile(np.arange(10), workers),
                rng.integers(0, workers // 23, rows),
            ],
            axis=1,
        ).astype(np.uint32)
    )
    return categories, rng.standard_normal(rows)


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    # Without the seconds since the log began, and the indent.
    return [_said(r) for r in caplog.records]


def _said(record: logging.LogRecord) -> str:
    return record.getMessage().split("] ", 1)[1].strip()


def test_solve_reports_its_phases_on_the_within_logger(caplog):
    categories, y = _problem()
    with caplog.at_level(logging.INFO, logger="within"):
        within.solve(categories, y)
    messages = _messages(caplog)
    # One call, its setup and its solve inside, as Rust's `solve` makes it.
    assert messages[:2] == ["within", "setup"]
    assert messages[-1].startswith("within done in ")
    assert any(m.startswith("design: 9 observations") for m in messages)
    assert any(m.startswith("solve: 1 column") for m in messages)
    assert any(m.startswith("converged 1 of 1") for m in messages)
    assert all(r.name == "within" for r in caplog.records)


def test_nothing_is_logged_above_warning(caplog):
    categories, y = _problem()
    with caplog.at_level(logging.WARNING, logger="within"):
        within.solve(categories, y)
    assert not caplog.records


def test_a_level_changed_after_the_first_call_takes_effect(caplog):
    categories, y = _problem()
    with caplog.at_level(logging.WARNING, logger="within"):
        within.solve(categories, y)
        assert not caplog.records
        with caplog.at_level(logging.INFO, logger="within"):
            within.solve(categories, y)
    assert any(m.startswith("converged") for m in _messages(caplog))


def test_a_batch_reports_its_columns_at_debug(caplog):
    categories, y = _problem()
    Y = np.stack([y, 2.0 * y], axis=1)
    with caplog.at_level(logging.DEBUG, logger="within"):
        within.solve_batch(categories, Y)
    messages = _messages(caplog)
    assert "2 columns stopped: normal-equation tolerance met" in messages
    assert {"column 0", "column 1"} <= set(messages)


def test_results_are_bitwise_identical_at_every_level(caplog):
    categories, y = _problem()
    quiet = within.solve(categories, y)
    for level in (logging.WARNING, logging.INFO, logging.DEBUG, 5):
        with caplog.at_level(level, logger="within"):
            observed = within.solve(categories, y)
        assert np.array_equal(observed.x.view(np.uint64), quiet.x.view(np.uint64))
        assert np.array_equal(
            observed.demeaned.view(np.uint64), quiet.demeaned.view(np.uint64)
        )


class _RaiseOnConverged(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if _said(record).startswith("converged"):
            raise RuntimeError("handler failed")


def test_a_raising_handler_surfaces_as_its_own_exception(caplog):
    categories, y = _problem()
    logger = logging.getLogger("within")
    handler = _RaiseOnConverged()
    logger.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO, logger="within"):
            with pytest.raises(RuntimeError, match="handler failed"):
                within.solve(categories, y)
    finally:
        logger.removeHandler(handler)


def test_a_timeout_stops_a_long_solve_promptly():
    categories, y = _big(2_000_000)
    started = time.perf_counter()
    full = within.solve(categories, y)
    whole = time.perf_counter() - started
    timeout = whole / 4
    started = time.perf_counter()
    with pytest.raises(TimeoutError):
        within.solve(categories, y, control=within.Control(timeout=timeout))
    stopped = time.perf_counter() - started
    assert stopped < timeout + 0.25, (whole, timeout, stopped)
    assert full.converged


def test_the_application_handlers_keep_their_levels_and_stay_in_place(monkeypatch):
    # A terminal at INFO draws bars; a console handler set to ERROR still prints no INFO.
    import io
    import sys

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.ERROR)
    logger = logging.getLogger("within")
    root = logging.getLogger()
    before = (list(root.handlers), list(logger.handlers))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        categories, y = _big(200_000)
        within.solve(categories, y)
        assert stream.getvalue() == ""
        assert logger.handlers == [*before[1], handler]
        assert root.handlers == before[0]
    finally:
        logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)


def test_without_tqdm_info_still_logs(monkeypatch, caplog):
    import sys

    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    monkeypatch.setitem(sys.modules, "tqdm", None)
    monkeypatch.setitem(sys.modules, "tqdm.auto", None)
    categories, y = _problem()
    with caplog.at_level(logging.INFO, logger="within"):
        within.solve(categories, y)
    assert any(m.startswith("converged 1 of 1") for m in _messages(caplog))


def test_a_persistent_solver_logs_each_call_and_a_spent_timeout_stops_it(caplog):
    categories, y = _problem()
    with caplog.at_level(logging.INFO, logger="within"):
        solver = within.Solver(categories)
        assert _messages(caplog)[0] == "setup"
        caplog.clear()
        solver.solve(y)
        assert _messages(caplog)[0].startswith("solve: 1 column")
        caplog.clear()
        solver.solve_batch(np.stack([y, y], axis=1))
        assert _messages(caplog)[0].startswith("solve: 2 columns")
    with pytest.raises(TimeoutError):
        within.Solver(categories, control=within.Control(timeout=0.0))
    with pytest.raises(TimeoutError):
        solver.solve(y, control=within.Control(timeout=0.0))
    with pytest.raises(TimeoutError):
        solver.solve_batch(
            np.stack([y, y], axis=1), control=within.Control(timeout=0.0)
        )


def test_ctrl_c_stops_a_long_batch_on_few_rows_soon_after_the_signal():
    # Few rows, many columns: the batch's work, not its rows, decides whether a signal reaches it.
    import _thread
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        pytest.skip("Python delivers signals on the main thread only")
    rng = np.random.default_rng(0)
    n = 2000
    categories = np.asfortranarray(
        np.stack([rng.integers(0, 400, n), rng.integers(0, 300, n)], axis=1).astype(
            np.uint32
        )
    )
    Y = np.asfortranarray(rng.standard_normal((n, 2048)))
    options = within.LsmrOptions(tol=1e-14, maxiter=100_000)
    started = time.perf_counter()
    within.solve_batch(categories, Y, options=options, threads=1)
    whole = time.perf_counter() - started
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(whole / 10, _thread.interrupt_main)
    try:
        timer.start()
        started = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            within.solve_batch(categories, Y, options=options, threads=1)
        stopped = time.perf_counter() - started
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)
    assert stopped < whole / 2, (whole, stopped)


def test_the_finest_level_is_named_trace(caplog):
    assert logging.getLevelName(5) == "TRACE"
    with caplog.at_level("TRACE", logger="within"):
        within.solve(*_problem())
    assert {record.levelname for record in caplog.records} >= {"INFO", "TRACE"}


def _timings(control: within.Control) -> dict[str, float]:
    timings = dataclasses.asdict(control.timings)
    assert all(0 <= s <= timings["total"] for s in timings.values())
    return timings


def _ran(timings: dict[str, float]) -> set[str]:
    return {name for name, seconds in timings.items() if seconds > 0}


def test_a_control_says_what_each_part_of_a_call_took(caplog):
    categories, y = _big(200_000)
    additive = within.PreconditionerConfig.Additive()
    # With no log on, on the caller's thread or beside it.
    for rows in (10_000, 200_000):
        design, control = np.asfortranarray(categories[:rows]), within.Control()
        assert control.timings == within.Timings()
        within.solve(design, y[:rows], preconditioner=additive, control=control)
        timings = _timings(control)
        assert _ran(timings) == set(timings) - {"diagonal", "escalation"}
        assert timings["design"] + timings["schwarz"] <= timings["setup"]
        solve = timings["rhs"] + timings["lsmr"] + timings["fit"]
        assert solve <= timings["solve"]
        covered = timings["setup"] + timings["solve"]
        assert covered <= timings["total"]
        assert covered == pytest.approx(timings["total"], rel=0.05, abs=1e-3)
    assert not caplog.records


def test_a_solve_that_escalates_times_the_build_inside_it():
    categories, y = _big(50_000)
    stall = within.config.Staleness(window=1, threshold=0.0)
    adaptive = within.PreconditionerConfig.Adaptive(stall=stall)
    control = within.Control()
    within.solve(categories, y, preconditioner=adaptive, control=control)
    timings = _timings(control)
    assert _ran(timings) == set(timings)
    assert timings["schwarz"] <= timings["escalation"] <= timings["solve"]


def test_columns_solved_at_once_count_once():
    categories, y = _big(200_000)
    Y = np.asfortranarray(np.stack([np.roll(y, k) for k in range(8)], axis=1))
    # Loose enough that every column ends alone on the diagonal rung.
    options, control = within.LsmrOptions(tol=1e-2), within.Control()
    within.solve_batch(categories, Y, options=options, threads=4, control=control)
    assert _timings(control)["lsmr"] > 0


def test_a_control_sums_the_calls_it_is_passed_to():
    categories, y = _big(50_000)
    control = within.Control()
    solver = within.Solver(categories, control=control)
    built = _timings(control)
    assert _ran(built) == {"total", "setup", "design", "diagonal"}
    assert built["total"] == built["setup"]
    solver.solve(y, control=control)
    first = _timings(control)
    assert first["solve"] > 0
    assert first["total"] == pytest.approx(first["setup"] + first["solve"])
    solver.solve(y, control=control)
    second = _timings(control)
    assert second["solve"] > first["solve"]
    assert second["setup"] == first["setup"]


def test_a_reused_preconditioner_takes_no_build_time():
    categories, _ = _big(50_000)
    additive = within.PreconditionerConfig.Additive()
    building, reusing = within.Control(), within.Control()
    built = within.Solver(categories, preconditioner=additive, control=building)
    within.Solver(categories, preconditioner=built.preconditioner, control=reusing)
    assert building.timings.schwarz > 0
    assert reusing.timings.setup > 0 and reusing.timings.schwarz == 0


def test_a_stopped_call_keeps_its_timings():
    categories, y = _big(2_000_000)
    control = within.Control(timeout=0.02)
    with pytest.raises(TimeoutError):
        within.solve(categories, y, control=control)
    assert control.timings.total >= 0.02


def test_a_control_can_be_read_while_its_call_runs():
    import threading

    categories, y = _big(2_000_000)
    control = within.Control()
    call = threading.Thread(target=lambda: within.solve(categories, y, control=control))
    call.start()
    readings = []
    while call.is_alive():
        readings.append(control.timings.total)
        time.sleep(0.002)
    call.join()
    assert readings == sorted(readings)
    assert 0 < readings[len(readings) // 2] < control.timings.total


def _hard() -> tuple[np.ndarray, np.ndarray]:
    # Every column stalls on the diagonal, so the default climbs to Schwarz.
    row, k = np.arange(20_000), np.arange(5)[:, None]
    worker = row // 5
    firm = worker // 40 + row % 5 % 2
    categories = np.stack([worker, firm, row % 5], axis=1).astype(np.uint32)
    y = (row * (7919 + 13 * k) + k) % 1009 / 1009.0 - 0.5
    return np.asfortranarray(categories), np.asfortranarray(y.T)


def test_a_history_has_every_iteration_of_every_column():
    categories, Y = _hard()
    plain = within.solve_batch(categories, Y)
    control = within.Control(history=True)
    result = within.solve_batch(categories, Y, control=control)
    np.testing.assert_array_equal(plain.x, result.x)
    h = control.history
    assert isinstance(h, within.History)
    assert len({len(a) for a in dataclasses.asdict(h).values()}) == 1
    for column, iterations in enumerate(result.iterations):
        own = h.column == column
        np.testing.assert_array_equal(h.iteration[own], np.arange(1, iterations + 1))
        assert list(dict.fromkeys(h.preconditioner[own])) == ["diagonal", "schwarz"]
        assert h.audited[own][-1]
        assert h.backward_error[own][-1] <= 1e-9 < h.backward_error[own][0]
        assert h.normal_eq[own][-1] == result.residual[column]
    assert control.timings.lsmr > 0


def test_a_history_tells_its_solves_apart_and_is_only_kept_when_asked():
    categories, Y = _hard()
    assert within.Control().history is None
    control = within.Control(history=True)
    assert len(control.history.solve) == 0
    solver = within.Solver(categories, control=control)
    options = within.LsmrOptions(maxiter=3)
    for column in range(2):
        solver.solve(np.ascontiguousarray(Y[:, column]), options, control=control)
    h = control.history
    np.testing.assert_array_equal(h.solve, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(h.iteration, [1, 2, 3, 1, 2, 3])


def test_the_log_has_no_line_per_iteration(caplog):
    categories, Y = _hard()
    control = within.Control(history=True)
    with caplog.at_level("TRACE", logger="within"):
        result = within.solve_batch(categories, Y, control=control)
    assert len(control.history.iteration) == sum(result.iterations)
    text = [record.getMessage() for record in caplog.records]
    assert any("audit at iteration" in line for line in text)
    assert not any("backward error" in line for line in text)


def test_a_control_refuses_a_bad_timeout():
    for timeout in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout"):
            within.Control(timeout=timeout)
    assert within.Control(timeout=2).timeout == 2.0
