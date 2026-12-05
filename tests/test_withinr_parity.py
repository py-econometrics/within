"""withinr (R) against within (Python): the same inputs give the same results.

Both bindings call one Rust core, so every number must agree bit for bit; what
differs is the surface: argument names, 1-based terms and columns in R, classed
conditions for exceptions. Run with ``pixi run -e r test-r``; the module skips
without rpy2 or an R that has withinr installed, unless
``WITHINR_PARITY_REQUIRED=1`` (set in CI) turns the skip into a failure.
"""

from __future__ import annotations

import importlib
import inspect
import os
import pickle

import numpy as np
import pytest
import within
from within import LsmrOptions, PreconditionerConfig
from within.config import LocalSolverConfig, Staleness

REQUIRED = os.environ.get("WITHINR_PARITY_REQUIRED") == "1"


def optional_module(name: str):
    """Import the R side: skip without it, or fail when the run requires it."""
    return importlib.import_module(name) if REQUIRED else pytest.importorskip(name)


ro = optional_module("rpy2.robjects")
packages = optional_module("rpy2.robjects.packages")
try:
    withinr = packages.importr("withinr")
except packages.PackageNotInstalledError:
    if REQUIRED:
        raise
    pytest.skip("the R package withinr is not installed", allow_module_level=True)

R = ro.r
PRECONDITIONERS = ["Off", "Diagonal", "Additive", "Adaptive"]
OPTIONS = {"tol": 1e-10, "maxiter": 500}


def r_vector(x: np.ndarray):
    return ro.FloatVector(x)


def r_matrix(x: np.ndarray):
    vector = ro.IntVector if x.dtype.kind in "iu" else ro.FloatVector
    return R.matrix(vector(x.ravel(order="F")), nrow=x.shape[0])


def field(result, name: str) -> np.ndarray:
    return np.asarray(result.rx2(name))


def r_config(variant: str):
    return R["$"](withinr.PreconditionerConfig, variant)()


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(2026)
    n = 3000
    categories = np.asfortranarray(
        np.column_stack([rng.integers(0, k, n) for k in (150, 40, 12)]).astype(
            np.uint32
        )
    )
    Y = np.asfortranarray(rng.standard_normal((n, 2)))
    return categories, Y, rng.standard_normal(n), rng.uniform(0.5, 2.0, n)


@pytest.mark.parametrize("variant", PRECONDITIONERS)
@pytest.mark.parametrize("weighted", [False, True])
def test_solve(panel, variant: str, weighted: bool) -> None:
    categories, Y, _, weights = panel
    y = np.ascontiguousarray(Y[:, 0])
    w = weights if weighted else None
    py = within.solve(
        categories,
        y,
        w,
        LsmrOptions(**OPTIONS),
        getattr(PreconditionerConfig, variant)(),
    )
    r = withinr.within_solve(
        r_matrix(categories),
        r_vector(y),
        weights=r_vector(w) if weighted else ro.NULL,
        options=withinr.LsmrOptions(**OPTIONS),
        preconditioner=r_config(variant),
    )
    assert np.array_equal(field(r, "x"), py.x)
    assert np.array_equal(field(r, "demeaned"), py.demeaned)
    assert field(r, "iterations")[0] == py.iterations
    assert field(r, "residual")[0] == py.residual
    assert bool(field(r, "converged")[0]) == py.converged


def test_solve_batch_and_threads(panel) -> None:
    categories, Y, _, weights = panel
    py = within.solve_batch(categories, Y, weights, threads=2)
    r = withinr.within_solve_batch(
        r_matrix(categories), r_matrix(Y), weights=r_vector(weights), threads=2
    )
    assert np.array_equal(field(r, "x"), py.x)
    assert np.array_equal(field(r, "demeaned"), py.demeaned)
    assert field(r, "iterations").tolist() == py.iterations


def test_varying_slopes_and_layout(panel) -> None:
    categories, Y, z, _ = panel
    y = np.ascontiguousarray(Y[:, 0])
    # A level whose slope covariate is zero throughout is unidentified.
    z = np.where(categories[:, 1] == 3, 0.0, z)
    firm, year = (np.ascontiguousarray(categories[:, j]) for j in (0, 1))
    py = within.solve([within.Effect(firm, True), within.Effect(year, False, [z])], y)
    r = withinr.within_solve(
        R.list(
            withinr.Effect(ro.IntVector(firm)),
            withinr.Effect(ro.IntVector(year), intercept=False, slopes=r_vector(z)),
        ),
        r_vector(y),
    )
    assert np.array_equal(field(r, "x"), py.x)
    assert np.array_equal(field(r, "demeaned"), py.demeaned)

    # R counts terms, columns and x positions from one; levels are the caller's labels.
    layout = r.rx2("layout")
    assert layout["n_dofs"]()[0] == py.layout.n_dofs()
    for term, level in [(0, int(firm[0])), (1, int(year[0]))]:
        index = layout["index"](term + 1, level, 1)[0]
        assert index == py.layout.index(term, level, 0) + 1
        address = layout["address"](index)
        assert [int(address.rx2(k)[0]) for k in ("term", "level", "column")] == [
            term + 1,
            level,
            1,
        ]
    unidentified = r.rx2("unidentified")
    assert [(u.term + 1, u.level, u.column + 1) for u in py.unidentified] == list(
        zip(
            *(
                np.asarray(unidentified.rx2(k)).tolist()
                for k in ("term", "level", "column")
            )
        )
    )
    assert len(py.unidentified) == 1


@pytest.mark.parametrize("variant", ["Diagonal", "Additive", "Adaptive"])
def test_solver_and_preconditioner(panel, variant: str) -> None:
    categories, Y, _, weights = panel
    y = np.ascontiguousarray(Y[:, 0])
    py_solver = within.Solver(
        within.Design(categories), weights, getattr(PreconditionerConfig, variant)()
    )
    r_solver = withinr.Solver(
        withinr.Design(r_matrix(categories)), r_vector(weights), r_config(variant)
    )
    py, r = py_solver.solve(y), r_solver["solve"](r_vector(y))
    assert np.array_equal(field(r, "demeaned"), py.demeaned)
    assert bool(r_solver["has_escalated"][0]) == py_solver.has_escalated

    py_map, r_map = py_solver.preconditioner, r_solver["preconditioner"]
    assert (r_map["nrows"][0], r_map["ncols"][0]) == (py_map.nrows, py_map.ncols)
    assert r_map["variant"][0] in repr(py_map)
    x = np.linspace(-1.0, 1.0, py_map.ncols)
    assert np.array_equal(np.asarray(r_map["apply"](r_vector(x))), py_map.apply(x))

    # One wire format: each binding restores the other's bytes.
    py_bytes = py_map.__reduce__()[1][0]
    from_python = withinr.Preconditioner(ro.vectors.ByteVector(py_bytes))
    from_r = within.Preconditioner(bytes(r_map["serialize"]()))
    assert pickle.loads(pickle.dumps(from_r)).nrows == py_map.nrows
    restored = withinr.within_solve(
        r_matrix(categories), r_vector(y), r_vector(weights), preconditioner=from_python
    )
    expected = within.solve(categories, y, weights, preconditioner=from_r)
    assert np.array_equal(field(restored, "demeaned"), expected.demeaned)


def test_configuration_defaults() -> None:
    options, r_options = LsmrOptions(), withinr.LsmrOptions()
    assert (options.tol, options.maxiter, options.local_size) == (
        r_options.rx2("tol")[0],
        r_options.rx2("maxiter")[0],
        None
        if r_options.rx2("local_size") == ro.NULL
        else r_options.rx2("local_size")[0],
    )
    local, r_local = LocalSolverConfig(), withinr.LocalSolverConfig()
    stall, r_stall = Staleness(), withinr.Staleness()
    scalar = lambda obj, *path: _descend(obj, path)[0]
    assert local.approx_chol.seed == scalar(r_local, "approx_chol", "seed")
    assert local.approx_chol.split_merge == scalar(
        r_local, "approx_chol", "split_merge"
    )
    assert local.dense_threshold == scalar(r_local, "dense_threshold")
    assert local.scaling.tolerance == scalar(r_local, "scaling", "tolerance")
    assert local.scaling.max_iterations == scalar(r_local, "scaling", "max_iterations")
    assert local.scaling.on_failure == scalar(r_local, "scaling", "on_failure")
    assert (
        "approximate" in repr(local.schur)
        and scalar(r_local, "schur", "mode") == "approximate"
    )
    assert (stall.window, stall.threshold) == (
        scalar(r_stall, "window"),
        scalar(r_stall, "threshold"),
    )


def _descend(obj, path):
    for name in path:
        obj = obj.rx2(name)
    return obj


@pytest.mark.parametrize(
    ("python", "r"),
    [
        (within.solve, "within_solve"),
        (within.solve_batch, "within_solve_batch"),
        (within.Solver, "Solver"),
        (within.Design, "Design"),
        (within.Effect, "Effect"),
        (LsmrOptions, "LsmrOptions"),
        (LocalSolverConfig, "LocalSolverConfig"),
        (Staleness, "Staleness"),
    ],
)
def test_argument_names(python, r: str) -> None:
    """A parameter added on one side (as ``threads`` was) fails here until ported."""
    r_names = list(R(f"names(formals(withinr::{r}))"))
    assert list(inspect.signature(python).parameters) == r_names


@pytest.mark.parametrize(
    ("y", "weights", "exception", "condition"),
    [
        ([1.0, np.nan, 3.0, 4.0], None, ValueError, "within_input_error"),
        ([1.0, 2.0, 3.0], None, ValueError, "within_input_error"),
        ([1.0, 2.0, 3.0, 4.0], [1.0, -1.0, 1.0, 1.0], ValueError, "within_input_error"),
    ],
)
def test_errors(y, weights, exception, condition: str) -> None:
    categories = np.asfortranarray(
        np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.uint32)
    )
    y = np.array(y)
    w = None if weights is None else np.array(weights)
    with pytest.raises(exception):
        within.solve(categories, y, w)
    classes = R(
        "function(...) tryCatch({withinr::within_solve(...); 'none'},"
        " error = function(e) class(e))"
    )(r_matrix(categories), r_vector(y), ro.NULL if w is None else r_vector(w))
    assert condition in list(classes)
