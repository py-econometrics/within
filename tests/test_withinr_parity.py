"""withinr (R) against within (Python): the same inputs give the same results.

Both bindings call one Rust core, so every number must agree bit for bit; what
differs is the surface: argument names, 1-based terms and columns in R, classed
conditions for exceptions. Run with ``pixi run -e r test-r``; the module skips
without rpy2 or an R that has withinr installed, unless
``WITHINR_PARITY_REQUIRED=1`` (set in CI) turns the skip into a failure.

A configuration is written once, as a plain dict (a *spec*), and built on both
sides by ``py_*`` and ``r_*``. The tests then cover

* every configuration object over the product of its parameters, compared
  field by field after each binding has resolved the defaults;
* every entry point (one-shot, batch, persistent ``Design`` and ``Solver``)
  over designs, weights, LSMR options and preconditioner variants;
* the whole local-solver and staleness space, solved;
* thread counts, argument names and defaults, and error kinds.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import itertools
import os
import pickle
import re
import warnings

import numpy as np
import pytest
import within
from within import LsmrOptions, PreconditionerConfig
from within.config import (
    ApproxCholConfig,
    ApproxSchurConfig,
    LocalSolverConfig,
    ScalingConfig,
    Schur,
    Staleness,
)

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

# Call an R function; report its value or its condition classes, and count the
# build warnings it signals.
R_CALL = R(
    """
    function(f, ...) {
      warnings <- 0L
      value <- withCallingHandlers(
        tryCatch(list(ok = f(...)), error = function(e) list(error = class(e))),
        within_build_warning = function(w) {
          warnings <<- warnings + 1L
          invokeRestart("muffleWarning")
        }
      )
      c(value, list(warnings = warnings))
    }
    """
)

INPUT_ERRORS = (ValueError, TypeError, OverflowError, IndexError)


# ---------------------------------------------------------------------------
# Specs: one description, two builders
# ---------------------------------------------------------------------------


def product(**axes):
    """Every combination of the axes; a value of ``...`` leaves the key out."""
    keys = list(axes)
    return [
        {k: v for k, v in zip(keys, values) if v is not ...}
        for values in itertools.product(*axes.values())
    ]


APPROX_CHOL = product(seed=[..., 0, 7, 2**40], split_merge=[..., 1, 4])
APPROX_SCHUR = product(split=[..., 1, 2, 5])
SCHUR = [("exact", None), ("approximate", None)] + [
    ("approximate", spec) for spec in APPROX_SCHUR
]
SCALING = product(
    tolerance=[..., 0.0, 0.5],
    max_iterations=[..., 0, 7],
    on_failure=[..., "warn", "error"],
)
STALENESS = product(window=[..., 1, 2, 9], threshold=[..., 0.0, 0.3, 0.95])
LSMR = product(tol=[..., 1e-12, 1e-4], maxiter=[..., 3, 400], local_size=[..., 0, 6])
# The local-solver space for the field-by-field comparison. Its nested
# objects are covered in full by their own tests, so two values each suffice.
LOCAL_SOLVER = product(
    approx_chol=[..., {}, {"seed": 7}, {"seed": 2**40, "split_merge": 4}],
    schur=[..., *SCHUR],
    dense_threshold=[..., 0, 3, 10_000],
    scaling=[..., {}, {"tolerance": 0.5}, {"max_iterations": 7, "on_failure": "error"}],
)
# The same axes, thinned to values that change the factorization, for solving.
LOCAL_SOLVER_SOLVED = product(
    approx_chol=[..., {"seed": 7}, {"split_merge": 1}, {"seed": 3, "split_merge": 4}],
    schur=[
        ...,
        ("exact", None),
        ("approximate", {"split": 1}),
        ("approximate", {"split": 5}),
    ],
    dense_threshold=[..., 0, 10_000],
    scaling=[..., {"tolerance": 0.0, "max_iterations": 0}, {"on_failure": "error"}],
)
VARIANTS = [
    None,
    {"variant": "Off"},
    {"variant": "Diagonal"},
    {"variant": "Additive"},
    {"variant": "Adaptive"},
    # Escalates on the first stalled ratio, so the Schwarz rung is built.
    {"variant": "Adaptive", "stall": {"window": 1, "threshold": 0.0}},
]


def label(spec) -> str:
    """A short pytest id for a spec."""
    if spec is None:
        return "default"
    text = re.sub(r"[{}'\" ]", "", repr(spec))
    return text or "empty"


def r_approx_chol(spec):
    # R has no 64-bit integers: a seed crosses as a double.
    return withinr.ApproxCholConfig(
        **{k: float(v) if k == "seed" else v for k, v in spec.items()}
    )


def py_schur(spec):
    mode, config = spec
    if mode == "exact":
        return Schur.exact()
    return Schur.approximate(None if config is None else ApproxSchurConfig(**config))


def r_schur(spec):
    mode, config = spec
    constructor = R["$"](withinr.Schur, mode)
    if mode == "exact" or config is None:
        return constructor()
    return constructor(withinr.ApproxSchurConfig(**config))


def py_local_solver(spec):
    kwargs = dict(spec)
    if "approx_chol" in kwargs:
        kwargs["approx_chol"] = ApproxCholConfig(**kwargs["approx_chol"])
    if "schur" in kwargs:
        kwargs["schur"] = py_schur(kwargs["schur"])
    if "scaling" in kwargs:
        kwargs["scaling"] = ScalingConfig(**kwargs["scaling"])
    return LocalSolverConfig(**kwargs)


def r_local_solver(spec):
    kwargs = dict(spec)
    if "approx_chol" in kwargs:
        kwargs["approx_chol"] = r_approx_chol(kwargs["approx_chol"])
    if "schur" in kwargs:
        kwargs["schur"] = r_schur(kwargs["schur"])
    if "scaling" in kwargs:
        kwargs["scaling"] = withinr.ScalingConfig(**kwargs["scaling"])
    return withinr.LocalSolverConfig(**kwargs)


def py_preconditioner(spec):
    if spec is None:
        return None
    kwargs = {k: v for k, v in spec.items() if k != "variant"}
    if "local_solver" in kwargs:
        kwargs["local_solver"] = py_local_solver(kwargs["local_solver"])
    if "stall" in kwargs:
        kwargs["stall"] = Staleness(**kwargs["stall"])
    return getattr(PreconditionerConfig, spec["variant"])(**kwargs)


def r_preconditioner(spec):
    if spec is None:
        return ro.NULL
    kwargs = {k: v for k, v in spec.items() if k != "variant"}
    if "local_solver" in kwargs:
        kwargs["local_solver"] = r_local_solver(kwargs["local_solver"])
    if "stall" in kwargs:
        kwargs["stall"] = withinr.Staleness(**kwargs["stall"])
    return R["$"](withinr.PreconditionerConfig, spec["variant"])(**kwargs)


def py_options(spec):
    return None if spec is None else LsmrOptions(**spec)


def r_options(spec):
    return ro.NULL if spec is None else withinr.LsmrOptions(**spec)


# ---------------------------------------------------------------------------
# Views: a resolved configuration as plain Python values
# ---------------------------------------------------------------------------


def r_get(obj, *path):
    """A scalar field of a nested R list, or ``None`` for ``NULL``."""
    for name in path:
        obj = obj.rx2(name)
        if obj == ro.NULL:
            return None
    value = obj[0]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def py_schur_view(schur):
    text = repr(schur)
    if text == "Schur.exact()":
        return ("exact", None)
    return (
        "approximate",
        int(re.fullmatch(r"Schur\.approximate\(split=(\d+)\)", text)[1]),
    )


def py_local_solver_view(config):
    return {
        "seed": config.approx_chol.seed,
        "split_merge": config.approx_chol.split_merge,
        "schur": py_schur_view(config.schur),
        "dense_threshold": config.dense_threshold,
        "tolerance": config.scaling.tolerance,
        "max_iterations": config.scaling.max_iterations,
        "on_failure": config.scaling.on_failure,
    }


def r_local_solver_view(config):
    mode = r_get(config, "schur", "mode")
    return {
        "seed": r_get(config, "approx_chol", "seed"),
        "split_merge": r_get(config, "approx_chol", "split_merge"),
        "schur": (mode, r_get(config, "schur", "config", "split")),
        "dense_threshold": r_get(config, "dense_threshold"),
        "tolerance": r_get(config, "scaling", "tolerance"),
        "max_iterations": r_get(config, "scaling", "max_iterations"),
        "on_failure": r_get(config, "scaling", "on_failure"),
    }


def py_preconditioner_view(config):
    view = {"variant": type(config).__name__}
    if hasattr(config, "local_solver"):
        view["local_solver"] = py_local_solver_view(config.local_solver)
    if hasattr(config, "stall"):
        view["stall"] = (config.stall.window, config.stall.threshold)
    return view


def r_preconditioner_view(config):
    view = {"variant": r_get(config, "variant")}
    names = list(config.names)
    if "local_solver" in names:
        view["local_solver"] = r_local_solver_view(config.rx2("local_solver"))
    if "stall" in names:
        stall = config.rx2("stall")
        view["stall"] = (r_get(stall, "window"), r_get(stall, "threshold"))
    return view


# ---------------------------------------------------------------------------
# Data and designs
# ---------------------------------------------------------------------------


def r_vector(x: np.ndarray):
    return ro.FloatVector(x)


def r_matrix(x: np.ndarray):
    vector = ro.IntVector if x.dtype.kind in "iu" else ro.FloatVector
    return R.matrix(vector(x.ravel(order="F")), nrow=x.shape[0])


@pytest.fixture(scope="module")
def panel():
    """Factors, responses, covariates and weights of one unbalanced panel."""
    rng = np.random.default_rng(2026)
    n = 1500
    categories = np.asfortranarray(
        np.column_stack([rng.integers(0, k, n) for k in (120, 35, 9)]).astype(np.uint32)
    )
    z = rng.standard_normal(n)
    return {
        "categories": categories,
        "Y": np.asfortranarray(rng.standard_normal((n, 3))),
        # A level whose slope covariate is zero throughout is unidentified.
        "z": np.where(categories[:, 1] == 3, 0.0, z),
        "z2": rng.standard_normal(n),
        "weights": rng.uniform(0.5, 2.0, n),
    }


DESIGNS = ["two_way", "three_way", "slopes", "slopes_only"]


@pytest.fixture(scope="module")
def designs(panel):
    """Each design in both forms: ``name -> (python, r)``."""
    categories, z, z2 = panel["categories"], panel["z"], panel["z2"]
    firm, year, group = (np.ascontiguousarray(categories[:, j]) for j in range(3))

    def effect(levels, intercept, slopes=()):
        return (
            within.Effect(levels, intercept, list(slopes)),
            withinr.Effect(
                ro.IntVector(levels),
                intercept=intercept,
                slopes=R.list(*[r_vector(s) for s in slopes]),
            ),
        )

    def terms(*effects):
        return [e[0] for e in effects], R.list(*[e[1] for e in effects])

    two_way = np.asfortranarray(categories[:, :2])
    return {
        "two_way": (two_way, r_matrix(two_way)),
        "three_way": (categories, r_matrix(categories)),
        "slopes": terms(
            effect(firm, True, [z]), effect(year, True), effect(group, True)
        ),
        "slopes_only": terms(effect(firm, True), effect(year, False, [z, z2])),
    }


# ---------------------------------------------------------------------------
# Running one case on each side, as comparable values
# ---------------------------------------------------------------------------

ENTRIES = ["solve", "solve_batch", "design", "solver", "solver_batch"]


def py_outcome(result, solver=None, caught=()):
    layout = result.layout
    terms = range(layout.n_terms())
    outcome = {
        "x": np.asarray(result.x),
        "demeaned": np.asarray(result.demeaned),
        "iterations": np.atleast_1d(result.iterations).tolist(),
        "converged": np.atleast_1d(result.converged).tolist(),
        "residual": np.atleast_1d(result.residual).tolist(),
        "unidentified": [(u.term, u.level, u.column) for u in result.unidentified],
        "layout": (
            layout.n_dofs(),
            [layout.n_levels(t) for t in terms],
            [layout.n_columns(t) for t in terms],
        ),
        "warnings": len(caught),
    }
    if solver is not None:
        outcome["escalated"] = solver.has_escalated
        built = solver.preconditioner
        outcome["preconditioner"] = (
            None
            if built is None
            else (
                built.nrows,
                built.ncols,
                py_preconditioner_view(built.config),
            )
        )
    return outcome


def r_outcome(result, n_warnings, solver=None):
    layout = result.rx2("layout")
    terms = range(1, int(layout["n_terms"]()[0]) + 1)
    unidentified = result.rx2("unidentified")
    outcome = {
        "x": np.asarray(result.rx2("x")),
        "demeaned": np.asarray(result.rx2("demeaned")),
        "iterations": np.asarray(result.rx2("iterations")).tolist(),
        "converged": [bool(c) for c in result.rx2("converged")],
        "residual": np.asarray(result.rx2("residual")).tolist(),
        # R counts terms and columns from one.
        "unidentified": [
            (int(t) - 1, int(level), int(c) - 1)
            for t, level, c in zip(
                *(unidentified.rx2(k) for k in ("term", "level", "column"))
            )
        ],
        "layout": (
            int(layout["n_dofs"]()[0]),
            [int(layout["n_levels"](t)[0]) for t in terms],
            [int(layout["n_columns"](t)[0]) for t in terms],
        ),
        "warnings": n_warnings,
    }
    if solver is not None:
        outcome["escalated"] = bool(solver["has_escalated"][0])
        built = solver["preconditioner"]
        outcome["preconditioner"] = (
            None
            if built == ro.NULL
            else (
                int(built["nrows"][0]),
                int(built["ncols"][0]),
                r_preconditioner_view(built["config"]),
            )
        )
    return outcome


def run_python(entry, design, panel, weighted, options, preconditioner, threads=None):
    """The outcome of one entry point, or the kind of error it raised."""
    y, Y = np.ascontiguousarray(panel["Y"][:, 0]), panel["Y"]
    weights = panel["weights"] if weighted else None
    options, preconditioner = py_options(options), py_preconditioner(preconditioner)
    solver = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if entry == "solve":
                result = within.solve(
                    design, y, weights, options, preconditioner, threads
                )
            elif entry == "solve_batch":
                result = within.solve_batch(
                    design, Y, weights, options, preconditioner, threads
                )
            elif entry == "design":
                handle = within.Design(design, threads)
                result = within.solve(
                    handle, y, weights, options, preconditioner, threads
                )
            else:
                solver = within.Solver(design, weights, preconditioner, threads)
                if entry == "solver":
                    result = solver.solve(y, options, threads)
                else:
                    result = solver.solve_batch(Y, options, threads)
    except INPUT_ERRORS:
        return {"error": "input"}
    except RuntimeError:
        return {"error": "runtime"}
    return py_outcome(result, solver, [w for w in caught if w.category is UserWarning])


def run_r(entry, design, panel, weighted, options, preconditioner, threads=None):
    y, Y = r_vector(panel["Y"][:, 0]), r_matrix(panel["Y"])
    weights = r_vector(panel["weights"]) if weighted else ro.NULL
    options, preconditioner = r_options(options), r_preconditioner(preconditioner)
    threads = ro.NULL if threads is None else threads
    solver, n_warnings = None, 0

    def call(function, *args):
        nonlocal n_warnings
        answer = R_CALL(function, *args)
        n_warnings += int(answer.rx2("warnings")[0])
        if "error" in list(answer.names):
            raise RError(list(answer.rx2("error")))
        return answer.rx2("ok")

    try:
        if entry == "solve":
            result = call(
                withinr.within_solve,
                design,
                y,
                weights,
                options,
                preconditioner,
                threads,
            )
        elif entry == "solve_batch":
            result = call(
                withinr.within_solve_batch,
                design,
                Y,
                weights,
                options,
                preconditioner,
                threads,
            )
        elif entry == "design":
            handle = call(withinr.Design, design, threads)
            result = call(
                withinr.within_solve,
                handle,
                y,
                weights,
                options,
                preconditioner,
                threads,
            )
        else:
            solver = call(withinr.Solver, design, weights, preconditioner, threads)
            if entry == "solver":
                result = call(solver["solve"], y, options, threads)
            else:
                result = call(solver["solve_batch"], Y, options, threads)
    except RError as error:
        return {"error": error.kind}
    return r_outcome(result, n_warnings, solver)


class RError(Exception):
    """An R condition, reduced to the kind withinr classes it as."""

    def __init__(self, classes):
        super().__init__(classes)
        if "within_input_error" in classes:
            self.kind = "input"
        elif "within_runtime_error" in classes:
            self.kind = "runtime"
        else:
            self.kind = f"unclassed: {classes}"


def assert_same(py, r) -> None:
    assert py.keys() == r.keys()
    for key in py:
        if isinstance(py[key], np.ndarray):
            assert np.array_equal(r[key], py[key]), key
        else:
            assert r[key] == py[key], key


def compare(
    entry, designs, design, panel, weighted, options, preconditioner, threads=None
):
    py_design, r_design = designs[design]
    py = run_python(entry, py_design, panel, weighted, options, preconditioner, threads)
    r = run_r(entry, r_design, panel, weighted, options, preconditioner, threads)
    assert_same(py, r)
    return py


# ---------------------------------------------------------------------------
# Configuration objects, field by field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", LOCAL_SOLVER, ids=label)
def test_local_solver_config(spec) -> None:
    assert r_local_solver_view(r_local_solver(spec)) == py_local_solver_view(
        py_local_solver(spec)
    )


@pytest.mark.parametrize("spec", APPROX_CHOL, ids=label)
def test_approx_chol_config(spec) -> None:
    py, r = ApproxCholConfig(**spec), r_approx_chol(spec)
    assert (r_get(r, "seed"), r_get(r, "split_merge")) == (py.seed, py.split_merge)


@pytest.mark.parametrize("spec", APPROX_SCHUR, ids=label)
def test_approx_schur_config(spec) -> None:
    assert (
        r_get(withinr.ApproxSchurConfig(**spec), "split")
        == ApproxSchurConfig(**spec).split
    )


@pytest.mark.parametrize("spec", SCALING, ids=label)
def test_scaling_config(spec) -> None:
    py, r = ScalingConfig(**spec), withinr.ScalingConfig(**spec)
    assert (py.tolerance, py.max_iterations, py.on_failure) == tuple(
        r_get(r, name) for name in ("tolerance", "max_iterations", "on_failure")
    )


@pytest.mark.parametrize("spec", STALENESS, ids=label)
def test_staleness(spec) -> None:
    py, r = Staleness(**spec), withinr.Staleness(**spec)
    assert (py.window, py.threshold) == (r_get(r, "window"), r_get(r, "threshold"))


@pytest.mark.parametrize("spec", LSMR, ids=label)
def test_lsmr_options(spec) -> None:
    py, r = LsmrOptions(**spec), withinr.LsmrOptions(**spec)
    assert (py.tol, py.maxiter, py.local_size) == tuple(
        r_get(r, name) for name in ("tol", "maxiter", "local_size")
    )


@pytest.mark.parametrize(
    "spec",
    [
        {"variant": "Off"},
        {"variant": "Diagonal"},
        *product(variant=["Additive"], local_solver=[..., {}, LOCAL_SOLVER_SOLVED[-1]]),
        *product(
            variant=["Adaptive"],
            local_solver=[..., {}, LOCAL_SOLVER_SOLVED[-1]],
            stall=[..., *STALENESS],
        ),
    ],
    ids=label,
)
def test_preconditioner_config(spec) -> None:
    assert r_preconditioner_view(r_preconditioner(spec)) == py_preconditioner_view(
        py_preconditioner(spec)
    )


# ---------------------------------------------------------------------------
# Solves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS, ids=label)
@pytest.mark.parametrize(
    "options", [None, {"tol": 1e-11, "maxiter": 400}, {"maxiter": 3}]
)
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("entry", ENTRIES)
def test_entry_points(
    panel, designs, entry, design, weighted, options, variant
) -> None:
    """Every entry point over designs, weights, options and variants."""
    compare(entry, designs, design, panel, weighted, options, variant)


@pytest.mark.parametrize("options", LSMR, ids=label)
@pytest.mark.parametrize("design", ["three_way", "slopes"])
@pytest.mark.parametrize("entry", ["solve", "solver_batch"])
def test_lsmr_options_solved(panel, designs, entry, design, options) -> None:
    compare(entry, designs, design, panel, True, options, {"variant": "Additive"})


@pytest.mark.parametrize("local_solver", LOCAL_SOLVER_SOLVED, ids=label)
@pytest.mark.parametrize(
    "variant",
    [
        {"variant": "Additive"},
        {"variant": "Adaptive", "stall": {"window": 1, "threshold": 0.0}},
    ],
    ids=["additive", "adaptive"],
)
@pytest.mark.parametrize("design", ["three_way", "slopes"])
def test_local_solver_solved(panel, designs, design, variant, local_solver) -> None:
    """The local-solver space, through the persistent solver so the built
    preconditioner's configuration is compared too."""
    spec = {**variant, "local_solver": local_solver}
    compare("solver", designs, design, panel, True, {"tol": 1e-11}, spec)


@pytest.mark.parametrize("stall", STALENESS, ids=label)
@pytest.mark.parametrize("design", ["three_way", "slopes_only"])
def test_staleness_solved(panel, designs, design, stall) -> None:
    spec = {"variant": "Adaptive", "stall": stall}
    compare("solver", designs, design, panel, False, {"tol": 1e-12}, spec)


@pytest.mark.parametrize("threads", [1, 2, 3])
@pytest.mark.parametrize("entry", ENTRIES)
def test_threads(panel, designs, entry, threads) -> None:
    """The count changes neither binding's numbers, nor their agreement."""
    one = compare(
        entry, designs, "slopes", panel, True, None, {"variant": "Additive"}, 1
    )
    many = compare(
        entry, designs, "slopes", panel, True, None, {"variant": "Additive"}, threads
    )
    assert_same(one, many)


def test_axes_change_the_solve(panel, designs) -> None:
    """The comparisons above mean something only if the parameters do: along
    each axis, at least two values must give Python a different solve."""

    def distinct(runs):
        return len(
            {(tuple(o["iterations"]), o["warnings"], o["x"].tobytes()) for o in runs}
        )

    def solved(design, options, spec):
        return run_python("solver", designs[design][0], panel, True, options, spec)

    tight = {"tol": 1e-11}
    for key in ("approx_chol", "schur", "dense_threshold", "scaling"):
        values = {repr(s.get(key)): s for s in LOCAL_SOLVER_SOLVED if set(s) <= {key}}
        runs = [
            solved("slopes", tight, {"variant": "Additive", "local_solver": s})
            for s in values.values()
        ]
        assert distinct(runs) > 1, key
    assert distinct(solved("three_way", o, {"variant": "Additive"}) for o in LSMR) > 1
    assert (
        distinct(
            solved("three_way", {"tol": 1e-12}, {"variant": "Adaptive", "stall": s})
            for s in STALENESS
        )
        > 1
    )
    assert distinct(solved("three_way", tight, v) for v in VARIANTS) > 1


# ---------------------------------------------------------------------------
# Built preconditioners
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["Diagonal", "Additive", "Adaptive"])
def test_preconditioner_apply_and_reuse(panel, variant: str) -> None:
    categories, weights = panel["categories"], panel["weights"]
    y = np.ascontiguousarray(panel["Y"][:, 0])
    spec = {"variant": variant}
    py_solver = within.Solver(categories, weights, py_preconditioner(spec))
    r_solver = withinr.Solver(
        r_matrix(categories), r_vector(weights), r_preconditioner(spec)
    )
    py_solver.solve(y), r_solver["solve"](r_vector(y))
    py_map, r_map = py_solver.preconditioner, r_solver["preconditioner"]
    assert r_map["variant"][0] in repr(py_map)
    x = np.linspace(-1.0, 1.0, py_map.ncols)
    for threads in (None, 2):
        applied = r_map["apply"](r_vector(x), ro.NULL if threads is None else threads)
        assert np.array_equal(np.asarray(applied), py_map.apply(x, threads))

    # A built map passed back in place of a configuration.
    reused = withinr.within_solve(
        r_matrix(categories), r_vector(y), r_vector(weights), preconditioner=r_map
    )
    expected = within.solve(categories, y, weights, preconditioner=py_map)
    assert np.array_equal(np.asarray(reused.rx2("demeaned")), expected.demeaned)
    assert np.asarray(reused.rx2("iterations"))[0] == expected.iterations


@pytest.mark.parametrize("variant", ["Diagonal", "Additive"])
def test_preconditioner_wire_format(panel, variant: str) -> None:
    """One wire format: each binding restores the other's bytes."""
    categories, weights = panel["categories"], panel["weights"]
    y = np.ascontiguousarray(panel["Y"][:, 0])
    spec = {"variant": variant}
    py_map = within.Solver(categories, weights, py_preconditioner(spec)).preconditioner
    r_map = withinr.Solver(
        r_matrix(categories), r_vector(weights), r_preconditioner(spec)
    )["preconditioner"]
    from_python = withinr.Preconditioner(
        ro.vectors.ByteVector(py_map.__reduce__()[1][0])
    )
    from_r = within.Preconditioner(bytes(r_map["serialize"]()))
    assert pickle.loads(pickle.dumps(from_r)).nrows == py_map.nrows
    assert r_preconditioner_view(from_python["config"]) == py_preconditioner_view(
        from_r.config
    )
    restored = withinr.within_solve(
        r_matrix(categories), r_vector(y), r_vector(weights), preconditioner=from_python
    )
    expected = within.solve(categories, y, weights, preconditioner=from_r)
    assert np.array_equal(np.asarray(restored.rx2("demeaned")), expected.demeaned)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("design", DESIGNS)
def test_layout_index_and_address(panel, designs, design) -> None:
    """Every coefficient's address, both ways; R is 1-based in term, column, x."""
    py_design, r_design = designs[design]
    y = np.ascontiguousarray(panel["Y"][:, 0])
    py_layout = within.solve(py_design, y).layout
    r_layout = withinr.within_solve(r_design, r_vector(y)).rx2("layout")
    n = py_layout.n_dofs()
    addresses = [py_layout.address(i) for i in range(n)]
    r_addresses = r_layout["address"](ro.IntVector(range(1, n + 1)))
    assert addresses == [
        (int(t) - 1, int(level), int(c) - 1)
        for t, level, c in zip(
            *(r_addresses.rx2(k) for k in ("term", "level", "column"))
        )
    ]
    terms, levels, columns = (ro.IntVector(v) for v in zip(*addresses))
    r_index = r_layout["index"](
        ro.IntVector([t + 1 for t in terms]),
        levels,
        ro.IntVector([c + 1 for c in columns]),
    )
    assert [int(i) - 1 for i in r_index] == [py_layout.index(*a) for a in addresses]


# ---------------------------------------------------------------------------
# Signatures
# ---------------------------------------------------------------------------

SIGNATURES = [
    (within.solve, "within_solve"),
    (within.solve_batch, "within_solve_batch"),
    (within.Solver, "Solver"),
    (within.Design, "Design"),
    (within.Effect, "Effect"),
    (within.Preconditioner, "Preconditioner"),
    (LsmrOptions, "LsmrOptions"),
    (LocalSolverConfig, "LocalSolverConfig"),
    (ApproxCholConfig, "ApproxCholConfig"),
    (ApproxSchurConfig, "ApproxSchurConfig"),
    (ScalingConfig, "ScalingConfig"),
    (Staleness, "Staleness"),
    (Schur.approximate, "Schur$approximate"),
    (Schur.exact, "Schur$exact"),
    (PreconditionerConfig.Off, "PreconditionerConfig$Off"),
    (PreconditionerConfig.Diagonal, "PreconditionerConfig$Diagonal"),
    (PreconditionerConfig.Additive, "PreconditionerConfig$Additive"),
    (PreconditionerConfig.Adaptive, "PreconditionerConfig$Adaptive"),
    (within.Solver.solve, "Solver(matrix(1:2, 2))$solve"),
    (within.Solver.solve_batch, "Solver(matrix(1:2, 2))$solve_batch"),
]


@pytest.mark.parametrize(("python", "r"), SIGNATURES, ids=[r for _, r in SIGNATURES])
def test_argument_names_and_defaults(python, r: str) -> None:
    """A parameter added on one side (as ``threads`` was) fails here until
    ported; so does a default that differs. R may default what Python requires."""
    parameters = [
        p for name, p in inspect.signature(python).parameters.items() if name != "self"
    ]
    names = R(f"names(formals(withinr::{r}))")
    assert [p.name for p in parameters] == ([] if names == ro.NULL else list(names))
    for parameter in parameters:
        if parameter.default in (inspect.Parameter.empty, ...):
            continue
        default = R(f"eval(formals(withinr::{r})${parameter.name})")
        expected = None if default == ro.NULL else default[0]
        assert expected == parameter.default, parameter.name


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def error_kind(call) -> str:
    try:
        call()
    except INPUT_ERRORS:
        return "input"
    except RuntimeError:
        return "runtime"
    return "none"


def r_error_kind(function, *args, **kwargs) -> str:
    answer = R_CALL(function, *args, **kwargs)
    if "error" not in list(answer.names):
        return "none"
    return RError(list(answer.rx2("error"))).kind


CONSTRUCTOR_ERRORS = [
    ("Staleness", {"window": 0}),
    ("Staleness", {"threshold": 1.0}),
    ("Staleness", {"threshold": -0.1}),
    ("ApproxSchurConfig", {"split": 0}),
    ("ApproxSchurConfig", {"split": -1}),
    ("ApproxCholConfig", {"seed": -1}),
    ("ApproxCholConfig", {"split_merge": -1}),
    ("ScalingConfig", {"on_failure": "bogus"}),
    ("ScalingConfig", {"max_iterations": -1}),
    ("LsmrOptions", {"maxiter": -1}),
    ("LsmrOptions", {"local_size": -1}),
    ("LocalSolverConfig", {"dense_threshold": -1}),
]


@pytest.mark.parametrize(("name", "kwargs"), CONSTRUCTOR_ERRORS, ids=label)
def test_constructor_errors(name: str, kwargs) -> None:
    python = getattr(within.config, name, None) or getattr(within, name)
    assert error_kind(lambda: python(**kwargs)) == "input"
    assert r_error_kind(getattr(withinr, name), **kwargs) == "input"


SMALL = np.asfortranarray(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.uint32))
CALL_ERRORS = {
    "nan response": {"y": [1.0, np.nan, 3.0, 4.0]},
    "infinite response": {"y": [1.0, np.inf, 3.0, 4.0]},
    "short response": {"y": [1.0, 2.0, 3.0]},
    "negative weight": {"weights": [1.0, -1.0, 1.0, 1.0]},
    "nan weight": {"weights": [1.0, np.nan, 1.0, 1.0]},
    "short weights": {"weights": [1.0, 1.0, 1.0]},
    "zero threads": {"threads": 0},
    "scaling tolerance out of range": {
        "preconditioner": {
            "variant": "Additive",
            "local_solver": {"scaling": {"tolerance": 5.0}},
        }
    },
}


@pytest.mark.parametrize("case", CALL_ERRORS)
@pytest.mark.parametrize("entry", ["solve", "solver"])
def test_call_errors(entry: str, case: str) -> None:
    arguments = {
        "y": [1.0, 2.0, 3.0, 5.0],
        "weights": None,
        "threads": None,
        **CALL_ERRORS[case],
    }
    y, weights = np.array(arguments["y"]), arguments["weights"]
    weights = None if weights is None else np.array(weights)
    spec, threads = arguments.get("preconditioner"), arguments["threads"]
    r_weights = ro.NULL if weights is None else r_vector(weights)
    r_threads = ro.NULL if threads is None else threads

    if entry == "solve":
        python = lambda: within.solve(
            SMALL, y, weights, None, py_preconditioner(spec), threads
        )
        r = r_error_kind(
            withinr.within_solve,
            r_matrix(SMALL),
            r_vector(y),
            r_weights,
            ro.NULL,
            r_preconditioner(spec),
            r_threads,
        )
    else:
        python = lambda: within.Solver(
            SMALL, weights, py_preconditioner(spec), threads
        ).solve(y)
        r = r_error_kind(
            R("function(design, y, ...) withinr::Solver(design, ...)$solve(y)"),
            r_matrix(SMALL),
            r_vector(y),
            r_weights,
            r_preconditioner(spec),
            r_threads,
        )
    kind = error_kind(python)
    assert kind != "none"
    assert r == kind


def test_effect_errors() -> None:
    levels, r_levels = np.array([0, 0, 1, 1], np.uint32), ro.IntVector([0, 0, 1, 1])
    cases = [
        (False, []),  # neither an intercept nor a slope
        (True, [np.ones(3)]),  # a slope of the wrong length
        (True, [np.array([1.0, np.nan, 1.0, 1.0])]),  # a slope that is not finite
    ]
    for intercept, slopes in cases:
        assert (
            error_kind(functools.partial(within.Effect, levels, intercept, slopes))
            == "input"
        )
        r_slopes = R.list(*[r_vector(s) for s in slopes])
        assert r_error_kind(withinr.Effect, r_levels, intercept, r_slopes) == "input"


def test_layout_errors() -> None:
    y = np.array([1.0, 2.0, 3.0, 5.0])
    py_layout = within.solve(SMALL, y).layout
    r_layout = withinr.within_solve(r_matrix(SMALL), r_vector(y)).rx2("layout")
    assert error_kind(lambda: py_layout.index(2, 0, 0)) == "input"
    assert r_error_kind(r_layout["index"], 3, 0, 1) == "input"
    assert error_kind(lambda: py_layout.address(py_layout.n_dofs())) == "input"
    assert r_error_kind(r_layout["address"], py_layout.n_dofs() + 1) == "input"
