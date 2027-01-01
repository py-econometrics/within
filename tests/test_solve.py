from __future__ import annotations

import warnings

import numpy as np
import pytest

from within import (
    CoefficientLayout,
    Control,
    Design,
    Effect,
    LsmrOptions,
    Preconditioner,
    PreconditionerConfig,
    Solver,
    solve,
)
from within.config import LocalSolverConfig, ScalingConfig

from conftest import (
    as_solver_categories,
    every_preconditioner,
    every_preconditioner_map,
    generate_synthetic_data,
)


def assert_normal_equations_satisfied(cats, y, result, tol, weights=None):
    """Independent optimality oracle for a categorical fixed-effects design.

    Recomputes the relative normal-equation residual
    ``||D^T W (y - Dx)|| / ||D^T W y||`` from ``result.demeaned`` (``y - Dx``,
    produced separately from the LSMR recurrence) and the raw categories. Unlike
    ``result.normal_eq_residual`` -- now the solver's own stopping estimate -- this cannot
    be satisfied by the solver merely reporting convergence.
    """
    y = np.asarray(y, dtype=np.float64)
    demeaned = np.asarray(result.demeaned, dtype=np.float64)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64)
    num_sq = den_sq = 0.0
    for c in cats:
        c = np.asarray(c)
        num_sq += np.square(np.bincount(c, weights=w * demeaned)).sum()
        den_sq += np.square(np.bincount(c, weights=w * y)).sum()
    relative = num_sq**0.5 / max(den_sq**0.5, 1e-15)
    assert relative < tol, (
        f"independent normal-equation residual {relative} exceeds {tol}"
    )


def test_coefficient_layout_locates_unidentified_and_round_trips():
    # firm level 2 is a singleton in the (non-first) slope term, so its slope
    # direction is unidentified.
    worker = np.array([0, 0, 1, 1, 2, 2], np.uint32)
    firm = np.array([2, 0, 0, 1, 1, 0], np.uint32)
    x = np.array([0.5, -1.0, 0.3, 2.0, -0.7, 1.1])
    y = np.array([1.0, 2.0, 3.0, 1.5, 0.4, -0.2])

    res = solve([Effect(worker, True), Effect(firm, True, [x])], y)
    layout = res.layout
    assert isinstance(layout, CoefficientLayout)
    assert layout.n_dofs == len(res.x)
    assert [
        (layout.n_levels(t), layout.n_columns(t)) for t in range(layout.n_terms)
    ] == [
        (3, 1),
        (3, 2),
    ]

    # The reported unidentified direction resolves to a zero coefficient slot.
    (u,) = res.unidentified
    assert res.x[layout.index(u.term, u.level, u.column)] == 0.0

    # UnidentifiedDirection is a frozen value type: a repeated solve yields a
    # distinct-but-equal instance that reprs identically, compares/hashes equal,
    # dedups in a set, and is unequal to an arbitrary object.
    (u2,) = solve([Effect(worker, True), Effect(firm, True, [x])], y).unidentified
    assert u is not u2
    assert repr(u) == "UnidentifiedDirection(term=1, level=2, column=1)"
    assert u == u2 and hash(u) == hash(u2)
    assert len({u, u2}) == 1
    assert u != (u.term, u.level, u.column)

    # index and address are mutual inverses over the whole vector.
    for i in range(layout.n_dofs):
        assert layout.index(*layout.address(i)) == i

    # A column's slots hold the term's labels in order.
    for term, column in [(0, 0), (1, 0), (1, 1)]:
        slots = [layout.index(term, at, column) for at in layout.labels(term)]
        assert slots == list(range(layout.n_dofs)[layout.slots(term, column)])

    # Out-of-range coordinates raise instead of reading the wrong coefficient.
    with pytest.raises(IndexError):
        layout.index(u.term, u.level, layout.n_columns(u.term))
    with pytest.raises(IndexError):
        layout.address(layout.n_dofs)
    with pytest.raises(IndexError):
        layout.slots(u.term, layout.n_columns(u.term))
    with pytest.raises(IndexError):
        layout.labels(layout.n_terms)
    # So do -1, pandas' code for a missing label, and a label too large for one.
    for args in [(-1, 0, 0), (0, -1, 0), (0, 2**32, 0), (0, 0, -1)]:
        with pytest.raises(IndexError):
            layout.index(*args)
    for method in (layout.n_levels, layout.n_columns, layout.labels, layout.address):
        with pytest.raises(IndexError):
            method(-1)
    with pytest.raises(IndexError):
        layout.slots(0, -1)


def test_a_design_lays_out_a_start_from_another_sample():
    (worker, firm), _, y = generate_synthetic_data([300, 40], 5_000)
    categories = as_solver_categories([7 * worker, 5 + 3 * firm])
    full = solve(categories, y)

    some = worker % 3 == 0
    part = np.asfortranarray(categories[some])
    design, cold = Design(part), solve(part, y[some])
    addresses = [design.layout.address(i) for i in range(design.n_dofs)]
    start = full.x[[full.layout.index(*at) for at in addresses]]
    resumed = solve(design, y[some], start=start)
    assert len({design.layout, cold.layout, full.layout}) == 2
    assert resumed.converged and resumed.iterations < cold.iterations


def test_free_solve_positional_order_is_weights_then_options():
    # Pins (design, y, weights, options, ...): a weights array 3rd and
    # LsmrOptions 4th must be accepted. A re-swap would parse the array as
    # options (and LsmrOptions as weights) and raise.
    rng = np.random.default_rng(0)
    cats = as_solver_categories(
        [rng.integers(0, 8, size=300), rng.integers(0, 6, size=300)]
    )
    y = rng.standard_normal(300)
    w = rng.uniform(0.5, 2.0, size=300)
    result = solve(cats, y, w, LsmrOptions(maxiter=2000))
    assert result.converged


def test_one_shot_solve_surfaces_build_warnings():
    # A frustrated slope design with scaling certification disabled emits a
    # build warning; the one-shot solve must re-emit it, matching
    # the persistent Solver (#103).
    f = np.array([0, 0, 0, 1, 1, 1], np.uint32)
    g = np.array([0, 1, 2, 0, 1, 2], np.uint32)
    z = np.array([-2.0, 1.0, 1.0, -1.0, -1.0, 2.0])
    y = np.array([1.0, -2.0, 0.5, 3.0, -1.5, 2.5])

    design = [Effect(f, True, [z]), Effect(g, True)]
    precond = PreconditionerConfig.Additive(
        local_solver=LocalSolverConfig(scaling=ScalingConfig(max_iterations=0))
    )

    def user_warnings(call):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            call()
        return [str(w.message) for w in record if issubclass(w.category, UserWarning)]

    persistent = user_warnings(lambda: Solver(design, preconditioner=precond))
    assert persistent, "fixture should emit a build warning"
    assert user_warnings(lambda: solve(design, y, preconditioner=precond)) == persistent


@pytest.fixture()
def problem():
    """Two-factor problem with 50 levels each, 10k observations."""
    np.random.seed(42)
    cats = [
        np.random.randint(0, 50, size=10_000),
        np.random.randint(0, 50, size=10_000),
    ]
    y = np.random.randn(10_000)
    return cats, y


class TestSolveDefaults:
    def test_default_config(self, problem):
        cats, y = problem
        result = solve(as_solver_categories(cats), y)
        assert result.converged
        assert result.iterations > 0
        # `normal_eq_residual` is an estimate, not the certified quantity: accuracy is the oracle's.
        assert_normal_equations_satisfied(cats, y, result, 1e-6)

    def test_residual_falls_as_the_solve_goes_on(self, problem):
        cats, y = problem
        categories = as_solver_categories(cats)
        first, second, third = (
            solve(categories, y, options=LsmrOptions(maxiter=k)).normal_eq_residual
            for k in (1, 2, 3)
        )
        assert first > second > third > 0


class TestPreconditioners:
    @every_preconditioner
    def test_converges(self, problem, precond):
        cats, y = problem
        result = solve(
            as_solver_categories(cats),
            y,
            options=LsmrOptions(),
            preconditioner=precond,
        )
        assert result.converged
        assert np.all(np.isfinite(result.x))
        assert_normal_equations_satisfied(cats, y, result, 1e-6)


class TestSolveResult:
    def test_result_fields(self, problem):
        cats, y = problem
        result = solve(as_solver_categories(cats), y)
        assert isinstance(result.x, np.ndarray)
        assert result.x.dtype == np.float64
        assert len(result.x) == 100  # 50 + 50 levels
        assert result.unidentified == []


class TestContiguityWarning:
    def test_c_contiguous_warns(self, problem):
        cats, y = problem
        cats_c = np.column_stack(cats).astype(np.uint32)  # C-contiguous
        assert not cats_c.flags["F_CONTIGUOUS"]
        with pytest.warns(UserWarning, match="not F-contiguous"):
            solve(cats_c, y)

    def test_f_contiguous_no_warning(self, problem):
        cats, y = problem
        cats_f = as_solver_categories(cats)  # F-contiguous
        assert cats_f.flags["F_CONTIGUOUS"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            solve(cats_f, y)

    def test_column_reversed_f_view_no_warning(self, problem):
        # Reversing columns keeps each column contiguous (row stride == itemsize),
        # so ingest borrows them zero-copy and no warning applies.
        cats, y = problem
        cats_rev = as_solver_categories(cats)[:, ::-1]
        assert cats_rev.strides[0] == cats_rev.itemsize
        assert cats_rev.strides[1] < 0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            solve(cats_rev, y)


# ---------------------------------------------------------------------------
# Solver class tests
# ---------------------------------------------------------------------------


class TestSolver:
    def test_multiple_solvers_share_persistent_slope_design(self):
        f = np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32)
        g = np.array([0, 1, 2, 0, 1, 2], dtype=np.uint32)
        z = np.array([-2.0, 1.0, 1.0, -1.0, -1.0, 2.0])
        y = np.array([1.0, -2.0, 0.5, 3.0, -1.5, 2.5])
        weights = np.array([0.5, 2.0, 1.0, 3.0, 1.5, 0.75])
        effects = [Effect(f, True, [z]), Effect(g, True)]

        expected_unweighted = solve(effects, y)
        expected_weighted = solve(effects, y, weights=weights)

        design = Design(effects)
        unweighted = Solver(design)
        weighted = Solver(design, weights=weights)
        del design

        actual_unweighted = unweighted.solve(y)
        actual_weighted = weighted.solve(y)
        np.testing.assert_allclose(
            actual_unweighted.x, expected_unweighted.x, atol=1e-10
        )
        np.testing.assert_allclose(
            actual_unweighted.demeaned, expected_unweighted.demeaned, atol=1e-10
        )
        np.testing.assert_allclose(actual_weighted.x, expected_weighted.x, atol=1e-10)
        np.testing.assert_allclose(
            actual_weighted.demeaned, expected_weighted.demeaned, atol=1e-10
        )

    @every_preconditioner
    def test_solver_holds_a_map_exactly_when_requested(self, problem, precond):
        cats, y = problem
        solver = Solver(as_solver_categories(cats), preconditioner=precond)
        assert (solver.preconditioner is None) == isinstance(
            precond, PreconditionerConfig.Off
        )
        assert solver.solve(y).converged

    def test_solver_properties(self, problem):
        cats, y = problem
        solver = Solver(as_solver_categories(cats))
        assert solver.n_dofs == 100
        assert solver.n_obs == 10_000


class TestSolverBatch:
    def test_batch_matches_individual(self, problem):
        """Batch solve matches individual solves."""
        cats, y = problem
        categories = as_solver_categories(cats)
        solver = Solver(categories)

        y2 = np.random.randn(10_000)
        Y = np.column_stack([y, y2])

        batch = solver.solve(Y)
        r1 = solver.solve(y)
        r2 = solver.solve(y2)

        assert batch.x.shape == (100, 2)
        assert batch.demeaned.shape == (10_000, 2)
        np.testing.assert_allclose(batch.x[:, 0], r1.x, atol=1e-10)
        np.testing.assert_allclose(batch.x[:, 1], r2.x, atol=1e-10)
        np.testing.assert_allclose(batch.demeaned[:, 0], r1.demeaned, atol=1e-10)
        np.testing.assert_allclose(batch.demeaned[:, 1], r2.demeaned, atol=1e-10)

    def test_each_column_reports_its_own_outcome(self, problem):
        cats, y = problem
        solver = Solver(as_solver_categories(cats))
        options = LsmrOptions(maxiter=1)
        batch = solver.solve(np.column_stack([np.zeros_like(y), y]), options)
        single = solver.solve(y, options)
        assert batch.stop.tolist() == ["exact", "iteration_limit"]
        errors = pytest.approx([np.nan, single.backward_error], nan_ok=True)
        assert batch.backward_error == errors and single.backward_error > options.tol
        assert (~batch.converged).tolist() == [False, True]
        assert batch.iterations.tolist() == [0, 1]
        assert batch.normal_eq_residual == pytest.approx(
            [0.0, single.normal_eq_residual]
        )

    def test_a_solve_says_why_it_did_not_converge(self):
        # Two terms in a chain, on which a smooth start has next to no gradient.
        n = 399
        i = np.arange(2 * n)
        cats = as_solver_categories([i // 2 + i % 2, i // 2])
        y = np.random.default_rng(0).standard_normal(2 * n)
        smooth = 1e4 * np.cos(np.pi * (np.arange(n) + 0.5) / n)
        start = np.concatenate([np.zeros(n + 1), smooth])
        solver = Solver(cats, preconditioner=PreconditionerConfig.Diagonal())
        refuted = solver.solve(y, LsmrOptions(tol=1e-2), start=start)
        assert refuted.stop == "start_refuted" and np.isnan(refuted.backward_error)

        solver = Solver(cats, preconditioner=PreconditionerConfig.Additive())
        floor = solver.solve(y, LsmrOptions(tol=1e-17))
        assert floor.stop == "floor" and floor.backward_error > 1e-17
        assert not refuted.converged and not floor.converged

    def test_one_response_gives_plain_values(self, problem):
        cats, y = problem
        categories = as_solver_categories(cats)
        result = solve(categories, y)
        assert result.x.shape == (100,) and result.demeaned.shape == y.shape
        assert result.stop == "converged" and result.converged is True
        assert 0 < result.backward_error <= LsmrOptions().tol
        assert isinstance(result.iterations, int)
        assert isinstance(result.normal_eq_residual, float)
        # A matrix of one column is still a matrix.
        column = solve(categories, y[:, None])
        assert column.converged.shape == column.stop.shape == (1,)
        assert column.converged and column.backward_error == result.backward_error


class TestSolverSerde:
    @every_preconditioner_map
    def test_preconditioner_reuse(self, problem, precond):
        """Extract the map, hand it to a new Solver, and get the same solution."""
        cats, y = problem
        categories = as_solver_categories(cats)

        solver1 = Solver(categories, preconditioner=precond)
        r1 = solver1.solve(y)

        built = solver1.preconditioner
        assert isinstance(built, Preconditioner)
        assert built.nrows > 0

        control = Control()
        solver2 = Solver(categories, preconditioner=built, control=control)
        r2 = solver2.solve(y, control=control)
        assert control.timings.preconditioner == 0
        np.testing.assert_allclose(r2.x, r1.x, atol=1e-10)

    @every_preconditioner_map
    def test_preconditioner_pickle_and_reuse(self, problem, precond):
        """A pickled map applies identically and rebuilds a Solver with the same solution."""
        import pickle

        cats, y = problem
        categories = as_solver_categories(cats)

        solver1 = Solver(categories, preconditioner=precond)
        r1 = solver1.solve(y)
        built = solver1.preconditioner

        x = np.arange(built.ncols, dtype=np.float64) + 0.25
        np.testing.assert_array_equal(built.apply(x), built.apply(x))

        built2 = pickle.loads(pickle.dumps(built))
        np.testing.assert_array_equal(built.apply(x), built2.apply(x))

        solver2 = Solver(categories, preconditioner=built2)
        r2 = solver2.solve(y)
        np.testing.assert_allclose(r2.x, r1.x, atol=1e-10)


class TestFreeSolveOfSeveral:
    """Tests for the free function with a matrix of responses."""

    def test_effect_terms_match_individual(self):
        # Far more rows than coefficients, or the weights would not change the fit.
        rng = np.random.default_rng(0)
        f = rng.integers(0, 5, size=200, dtype=np.uint32)
        g = rng.integers(0, 4, size=200, dtype=np.uint32)
        z = rng.standard_normal(200)
        weights = rng.uniform(0.1, 10.0, size=200)
        Y = rng.standard_normal((200, 2))
        effects = [Effect(f, True, [z]), Effect(g, True)]
        batch = solve(effects, Y, weights=weights)
        for j in range(Y.shape[1]):
            single = solve(effects, Y[:, j].copy(), weights=weights)
            np.testing.assert_allclose(batch.x[:, j], single.x, atol=1e-10)
            np.testing.assert_allclose(
                batch.demeaned[:, j], single.demeaned, atol=1e-10
            )


class TestGenerateSyntheticData:
    def test_basic(self):
        cats, x_true, y = generate_synthetic_data([100, 100], 10_000)
        assert len(cats) == 2
        assert all(len(c) == 10_000 for c in cats)
        assert x_true.shape == (200,)
        assert y.shape == (10_000,)

    def test_deterministic(self):
        c1, x1, y1 = generate_synthetic_data([50, 50], 5_000, seed=123)
        c2, x2, y2 = generate_synthetic_data([50, 50], 5_000, seed=123)
        np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)


class TestDesign:
    def test_persistent_design_metadata_compacts_labels(self):
        categories = np.asfortranarray(
            np.array(
                [[10, 7], [1_000_000, 7], [10, 42], [1_000_000, 42]],
                dtype=np.uint32,
            )
        )

        design = Design(categories)

        assert design.n_obs == 4
        assert design.n_dofs == 4

    def test_copy_from_existing_design_survives_original(self):
        categories = np.asfortranarray(
            np.array([[10, 100], [20, 100], [10, 900], [20, 900]], np.uint32)
        )
        y = np.array([1.0, 2.0, 3.0, 4.0])
        expected = solve(categories, y)
        original = Design(categories)

        copied = Design(original)
        del original

        assert copied.n_obs == 4
        assert copied.n_dofs == 4
        actual = Solver(copied).solve(y)
        np.testing.assert_allclose(actual.x, expected.x, atol=1e-10)
        np.testing.assert_allclose(actual.demeaned, expected.demeaned, atol=1e-10)

    def test_owns_category_data(self, problem):
        cats, y = problem
        categories = as_solver_categories(cats)
        weights = np.linspace(0.5, 1.5, len(y))
        expected = solve(categories, y, weights=weights)

        design = Design(categories)
        categories.fill(0)

        actual = solve(design, y, weights=weights)
        np.testing.assert_allclose(actual.x, expected.x, atol=1e-10)
        np.testing.assert_allclose(actual.demeaned, expected.demeaned, atol=1e-10)


class TestEffectDesign:
    def test_intercept_only_matches_categories_path(self):
        # The issue's trust anchor: an intercept-only effect design must be
        # bit-identical to the equivalent categories-matrix solve.
        rng = np.random.default_rng(0)
        n = 300
        col0 = rng.integers(0, 4, size=n).astype(np.uint32)
        col1 = rng.integers(0, 6, size=n).astype(np.uint32)
        y = rng.standard_normal(n)

        categories = np.asfortranarray(np.column_stack([col0, col1]))
        from_categories = solve(categories, y)
        from_effects = solve(
            [Effect(col0, intercept=True), Effect(col1, intercept=True)], y
        )

        assert from_effects.converged
        np.testing.assert_array_equal(from_effects.x, from_categories.x)
        np.testing.assert_array_equal(from_effects.demeaned, from_categories.demeaned)


def _ring_panel():
    """Firms in a ring, each tied to the next by one worker who moves: slow from zero."""
    i = np.arange(20_000)
    firm = (i // 80 + (i % 80) // 75) % 250
    y = np.random.default_rng(0).standard_normal((i.size, 3)) + (i // 80 % 9)[:, None]
    return as_solver_categories([i // 10, firm, i % 10]), np.asfortranarray(y)


def test_a_start_saves_iterations():
    cats, y = _ring_panel()
    options = LsmrOptions(tol=1e-11, maxiter=5000)
    diagonal = PreconditionerConfig.Diagonal()
    solver = Solver(cats, preconditioner=diagonal)
    cold = solver.solve(y, options=options)
    few = min(cold.iterations) / 4
    for order in "FC":
        start = np.array(cold.x, order=order)
        several = solver.solve(y, options=options, start=start)
        assert all(several.converged) and max(several.iterations) < few
        np.testing.assert_allclose(several.demeaned, cold.demeaned, atol=1e-8)

        one = solve(
            cats, y[:, 0], options=options, preconditioner=diagonal, start=start[:, 0]
        )
        assert one.converged and one.iterations < few


@pytest.mark.parametrize(
    "start, message",
    [
        (np.zeros((2260, 2)), "same columns"),
        (np.zeros((2259, 3)), "start of response 0 has length 2259, expected 2260"),
        (np.full((2260, 3), [0, 0, np.nan]), "start of response 2 at index 0 must"),
    ],
)
def test_a_start_that_does_not_fit_raises(start, message):
    cats, y = _ring_panel()
    with pytest.raises(ValueError, match=message):
        solve(cats, y, start=start)
    with pytest.raises(ValueError, match=message):
        Solver(cats).solve(y, start=start)
