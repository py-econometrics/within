"""within's log through Python `logging`, and the `timeout` that stops a call."""

from __future__ import annotations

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
    return [r.getMessage().strip() for r in caplog.records]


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


def test_a_batch_reports_per_column_and_per_iteration_only_at_trace(caplog):
    categories, y = _problem()
    Y = np.stack([y, 2.0 * y], axis=1)
    with caplog.at_level(logging.DEBUG, logger="within"):
        within.solve_batch(categories, Y)
    messages = _messages(caplog)
    assert "2 columns stopped: normal-equation tolerance met" in messages
    assert not [m for m in messages if m.startswith("iteration ")]
    caplog.clear()
    with caplog.at_level(5, logger="within"):
        within.solve_batch(categories, Y)
    messages = _messages(caplog)
    assert sorted(
        m.split(":")[0]
        for m in messages
        if m.startswith("column ") and "tolerance met" in m
    ) == [
        "column 0",
        "column 1",
    ]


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


def test_trace_reports_every_iteration(caplog):
    categories, y = _problem()
    with caplog.at_level(5, logger="within"):
        observed = within.solve(categories, y)
    iterations = [m for m in _messages(caplog) if m.startswith("iteration ")]
    assert len(iterations) == observed.iterations


class _RaiseOnConverged(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().strip().startswith("converged"):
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
        within.solve(categories, y, timeout=timeout)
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
        within.Solver(categories, timeout=0.0)
    with pytest.raises(TimeoutError):
        solver.solve(y, timeout=0.0)
    with pytest.raises(TimeoutError):
        solver.solve_batch(np.stack([y, y], axis=1), timeout=0.0)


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
    Y = np.asfortranarray(rng.standard_normal((n, 128)))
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
