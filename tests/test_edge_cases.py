"""Edge case tests for the within fixed-effects solver.

Covers: NaN/Inf input rejection, non-contiguous arrays, empty batches, and solver
options reaching the solver. Pathological-weight tolerance
(zero/negative/tiny/huge) is covered with strong oracles on the Rust side
(edge_cases.rs); the binding only needs the NaN/Inf validation contract here.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from within import LsmrOptions, PreconditionerConfig, solve, solve_batch

from conftest import as_solver_categories


# ---------------------------------------------------------------------------
# NaN / Inf validation (binding contract)
# ---------------------------------------------------------------------------


class TestNanInfPropagation:
    def test_nan_in_y_rejected(self):
        """NaN in y should be rejected at LsmrOptions input validation."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1.0, np.nan, 3.0])
        with pytest.raises(ValueError, match="finite"):
            solve(cats, y)

    def test_inf_in_y_rejected(self):
        """Inf in y should be rejected at LsmrOptions input validation."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1.0, np.inf, 3.0])
        with pytest.raises(ValueError, match="finite"):
            solve(cats, y)

    def test_nan_in_weights_rejected(self):
        """NaN in weights should be rejected at build validation."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1.0, 2.0, 3.0])
        w = np.array([1.0, np.nan, 1.0])
        with pytest.raises(ValueError, match="finite"):
            solve(cats, y, weights=w)

    def test_inf_in_weights_rejected(self):
        """Inf in weights should be rejected at build validation."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1.0, 2.0, 3.0])
        w = np.array([1.0, np.inf, 1.0])
        with pytest.raises(ValueError, match="finite"):
            solve(cats, y, weights=w)


# ---------------------------------------------------------------------------
# Solver configuration limits
# ---------------------------------------------------------------------------


class TestSolverConfigLimits:
    def test_maxiter_2_not_converged_on_hard_problem(self):
        """Extremely tight tolerance + 2 iterations should not converge."""
        rng = np.random.default_rng(42)
        cats = as_solver_categories(
            [rng.integers(0, 50, size=1000), rng.integers(0, 50, size=1000)]
        )
        y = rng.standard_normal(1000)
        result = solve(cats, y, options=LsmrOptions(maxiter=2, tol=1e-15))
        assert not result.converged
        assert np.all(np.isfinite(result.x))

    def test_tol_1_converges_immediately(self):
        """tol=1.0 (very loose) should converge in very few iterations."""
        rng = np.random.default_rng(0)
        cats = as_solver_categories(
            [rng.integers(0, 20, size=200), rng.integers(0, 20, size=200)]
        )
        y = rng.standard_normal(200)
        result = solve(cats, y, options=LsmrOptions(tol=1.0))
        assert result.converged
        assert result.iterations <= 5

    def test_local_size_saves_the_iterations_lost_to_rounding(self):
        """The solver partials one factor out and iterates on the other's 29 levels, so exact
        arithmetic takes at most 29 iterations. Weights over six decades make it take more."""
        n = 30
        cats = as_solver_categories(
            [np.repeat(np.arange(n), 2)[1:-1], np.repeat(np.arange(n - 1), 2)]
        )
        rng = np.random.default_rng(0)
        y = rng.standard_normal(len(cats))
        weights = 10 ** rng.uniform(-3, 3, size=len(cats))

        def iterations(local_size: int | None) -> int:
            options = LsmrOptions(local_size=local_size)
            off = PreconditionerConfig.Off()
            return solve(
                cats, y, weights=weights, options=options, preconditioner=off
            ).iterations

        assert iterations(n) < n
        assert iterations(None) > 1.5 * n


# ---------------------------------------------------------------------------
# Minimal / degenerate problem sizes
# ---------------------------------------------------------------------------


class TestMinimalProblemSizes:
    def test_empty_batch_returns_zero_column_results(self):
        """Y with zero columns returns well-shaped (n, 0) results."""
        cats = as_solver_categories([np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])])
        Y = np.empty((4, 0), dtype=np.float64)
        result = solve_batch(cats, Y)
        assert result.demeaned.shape == (4, 0)
        assert result.x.shape[1] == 0
        assert len(result.converged) == 0


# ---------------------------------------------------------------------------
# Non-contiguous input arrays (binding contract)
# ---------------------------------------------------------------------------


class TestNonContiguousInputs:
    def test_non_contiguous_y_gives_same_result_as_contiguous(self):
        """Non-contiguous y (slice of larger array) should give the same result."""
        cats = as_solver_categories(
            [np.array([0, 1, 0, 1, 2]), np.array([0, 0, 1, 1, 0])]
        )
        y_direct = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        # Build non-contiguous view with same values
        y_full = np.zeros(10, dtype=np.float64)
        y_full[::2] = y_direct
        y_strided = y_full[::2]
        assert not y_strided.flags["C_CONTIGUOUS"]

        result_contiguous = solve(cats, y_direct)
        result_strided = solve(cats, y_strided)

        assert result_contiguous.converged and result_strided.converged
        np.testing.assert_allclose(result_contiguous.x, result_strided.x, atol=1e-12)

    def test_non_contiguous_weights_gives_same_result_as_contiguous(self):
        """Non-contiguous weights should give the same result as contiguous."""
        cats = as_solver_categories(
            [np.array([0, 1, 0, 1, 2]), np.array([0, 0, 1, 1, 0])]
        )
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        w_direct = np.array([0.5, 1.0, 1.5, 0.8, 1.2])

        w_full = np.zeros(10, dtype=np.float64)
        w_full[::2] = w_direct
        w_strided = w_full[::2]
        assert not w_strided.flags["C_CONTIGUOUS"]

        result_contiguous = solve(cats, y, weights=w_direct)
        result_strided = solve(cats, y, weights=w_strided)

        assert result_contiguous.converged and result_strided.converged
        np.testing.assert_allclose(result_contiguous.x, result_strided.x, atol=1e-12)

    def test_c_contiguous_categories_emits_warning(self):
        """C-contiguous (row-major) categories should emit a UserWarning."""
        cats_c = np.array(
            [[0, 0], [1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.uint32, order="C"
        )
        assert cats_c.flags["C_CONTIGUOUS"]
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        with pytest.warns(UserWarning, match="F-contiguous"):
            solve(cats_c, y)

    def test_c_contiguous_categories_warns_once_in_batch(self):
        """solve_batch should emit the F-contiguity warning exactly once."""
        cats_c = np.array(
            [[0, 0], [1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.uint32, order="C"
        )
        Y = np.column_stack([np.arange(5.0), np.arange(5.0) ** 2])
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            solve_batch(cats_c, Y)
        contiguity = [w for w in record if "F-contiguous" in str(w.message)]
        assert len(contiguity) == 1
