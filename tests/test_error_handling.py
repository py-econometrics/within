from __future__ import annotations

import re

import numpy as np
import pytest

from within import (
    Effect,
    LsmrOptions,
    PreconditionerConfig,
    Solver,
    solve,
)
from within._within import ApproxSchurConfig, ScalingConfig

from conftest import as_solver_categories


class TestErrorHandling:
    def test_empty_categories_raises(self):
        """0-row categories should raise ValueError."""
        cats = np.empty((0, 2), dtype=np.uint32, order="F")
        y = np.array([], dtype=np.float64)
        with pytest.raises(ValueError):
            solve(cats, y)

    def test_no_factors_raises(self):
        """Rows without a factor should not be reported as missing rows."""
        with pytest.raises(ValueError, match="no terms"):
            solve(np.empty((0, 0), dtype=np.uint32), np.zeros(5))

    def test_non_finite_y_names_its_column(self):
        cats = np.arange(20, dtype=np.uint32)[:, None] % 4
        y = np.zeros((20, 4))
        y[17, 2] = y[0, 3] = np.nan
        with pytest.raises(ValueError, match="response 2 at index 17 must be finite"):
            solve(cats, y)

    def test_mismatched_weights_length_raises(self):
        """len(weights) != n_obs should raise."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1.0, 2.0, 3.0])
        weights = np.array([1.0, 2.0])  # wrong length
        with pytest.raises(ValueError):
            solve(cats, y, weights=weights)

    def test_wrong_dtype_categories(self):
        """float64 categories should raise a TypeError naming uint32."""
        cats = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64, order="F")
        y = np.array([1.0, 2.0])
        with pytest.raises(TypeError, match="uint32"):
            solve(cats, y)

    @pytest.mark.parametrize("dtype", [np.int64, np.uint16, np.uint64])
    def test_categories_of_another_integer_dtype_name_the_cast(self, dtype):
        """int64 is what np.unique and pandas.factorize give."""
        cats = np.array([[0, 0], [1, 1]], dtype=dtype, order="F")
        cast = (
            f"dtype {dtype.__name__}; cast codes in [0, 2**32) with .astype(np.uint32)"
        )
        with pytest.raises(TypeError, match=re.escape(cast)):
            solve(cats, np.array([1.0, 2.0]))

    def test_uint32_categories_of_another_shape_name_no_cast(self):
        with pytest.raises(TypeError, match="got a 1-D array of dtype uint32$"):
            solve(np.array([0, 1], dtype=np.uint32), np.array([1.0, 2.0]))

    def test_wrong_dtype_effect(self):
        """An Effect should name the argument and the dtype it got."""
        levels = np.array([0, 1, 0], dtype=np.uint32)
        z = np.ones(3)
        with pytest.raises(TypeError, match="levels must be .* uint32 .* dtype int64"):
            Effect(levels.astype(np.int64), True)
        with pytest.raises(TypeError, match=r"slopes\[1\] must be .* dtype float32"):
            Effect(levels, True, [z, z.astype(np.float32)])

    def test_wrong_dtype_y(self):
        """int32 y should raise a TypeError naming float64."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1, 2, 3], dtype=np.int32)
        with pytest.raises(TypeError, match="float64"):
            solve(cats, y)

    def test_wrong_dtype_weights(self):
        """float32 weights should raise a TypeError naming float64."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1.0, 2.0, 3.0])
        w = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        with pytest.raises(TypeError, match="float64"):
            solve(cats, y, weights=w)

    def test_1d_categories_raises(self):
        """1-D categories should raise TypeError."""
        cats = np.array([0, 1, 2], dtype=np.uint32)
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(TypeError):
            solve(cats, y)

    def test_invalid_config_type_raises(self):
        """String config should raise TypeError."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(TypeError):
            solve(cats, y, options="invalid")

    @pytest.mark.parametrize("shape", [(), (3, 1, 1)])
    def test_response_of_another_rank_raises(self, shape):
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        for call in (lambda y: solve(cats, y), Solver(cats).solve):
            with pytest.raises(TypeError, match=f"1-D or 2-D .* got a {len(shape)}-D"):
                call(np.ones(shape))

    @pytest.mark.parametrize("shape", [(2,), (2, 1), (2, 0)])
    def test_response_of_another_length_raises(self, shape):
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        for call in (lambda y: solve(cats, y), Solver(cats).solve):
            with pytest.raises(ValueError, match="y has 2 rows but the design has 3"):
                call(np.ones(shape))

    def test_invalid_preconditioner_type_raises(self):
        """String preconditioner should raise TypeError."""
        cats = as_solver_categories([np.array([0, 1, 0]), np.array([0, 0, 1])])
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(TypeError) as exc:
            solve(cats, y, preconditioner="invalid")
        assert "PreconditionerConfig.Diagonal" in str(exc.value)

    @pytest.mark.parametrize(
        "call",
        [
            lambda design: solve(design, np.array([1.0, 2.0, 3.0])),
            lambda design: Solver(design),
        ],
        ids=["solve", "Solver"],
    )
    def test_invalid_design_type_raises(self, call):
        """An unsupported design input should raise TypeError naming the accepted forms."""
        with pytest.raises(
            TypeError, match="Design, a 2-D uint32 array, or a list of Effect"
        ):
            call("invalid")

    def test_additive_schwarz_rejects_local_solver_type(self):
        """A wrong-type local_solver should raise at construction, not at solve."""
        with pytest.raises(TypeError):
            PreconditionerConfig.Additive(local_solver="invalid")

    @pytest.mark.parametrize("tol", [-1.0, np.nan, np.inf])
    def test_invalid_tol_raises(self, tol):
        """At construction, not at solve."""
        with pytest.raises(ValueError, match="^tol must be finite and nonnegative"):
            LsmrOptions(tol=tol)

    @pytest.mark.parametrize("tolerance", [-1.0, 1.0, np.nan])
    def test_invalid_scaling_tolerance_raises(self, tolerance):
        with pytest.raises(ValueError, match="scaling tolerance must lie in"):
            ScalingConfig(tolerance=tolerance)

    def test_approx_schur_config_split_zero_raises(self):
        """ApproxSchurConfig(split=0) should raise ValueError."""
        with pytest.raises(ValueError, match="^split must be >= 1$"):
            ApproxSchurConfig(split=0)

    def test_solution_overflow_is_a_runtime_error(self):
        """On a path graph x sums y along the path, so it overflows though y and its norm do not."""
        path = np.repeat(np.arange(3000), 2)
        cats = as_solver_categories([path[:-1], path[1:]])
        y = np.where(np.arange(len(cats)) % 2 == 0, 1e305, -1e305)
        options = LsmrOptions(maxiter=20_000)
        with pytest.raises(
            RuntimeError, match="non-finite value at lsmr: right-hand side 0: solution"
        ):
            solve(cats, y, options=options)


class TestEffectErrors:
    def test_empty_effect_raises(self):
        with pytest.raises(ValueError, match="intercept or at least one slope"):
            Effect(np.array([0, 1, 0], dtype=np.uint32), intercept=False)

    def test_slope_length_mismatch_names_slope(self):
        levels = np.array([0, 1, 0], dtype=np.uint32)
        with pytest.raises(ValueError, match="slope 0"):
            Effect(levels, intercept=True, slopes=[np.array([1.0, 2.0])])

    def test_terms_of_another_length_are_not_blamed_on_the_response(self):
        terms = [Effect(np.zeros(n, dtype=np.uint32), intercept=True) for n in (2, 3)]
        with pytest.raises(ValueError, match="term 1 has 3 observations, expected 2"):
            solve(terms, np.ones(3))

    def test_slope_term_alongside_other_terms_solves(self):
        levels = np.array([0, 1, 0], dtype=np.uint32)
        slope = [np.array([1.0, 2.0, 3.0])]
        y = np.array([1.0, 2.0, 3.0])
        # Cross-factor routing (#61): slope terms solve alongside others.
        result = solve(
            [
                Effect(levels, intercept=True, slopes=slope),
                Effect(levels, intercept=True),
            ],
            y,
        )
        assert result.converged
        assert np.all(np.isfinite(result.x))
