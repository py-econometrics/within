from __future__ import annotations

import pickle

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from within import Solver, solve

from conftest import every_preconditioner_map


@st.composite
def random_fe_problem(draw):
    """Generate a random fixed-effects problem.

    Returns (categories, y) where categories is F-contiguous uint32.
    """
    n_factors = draw(st.integers(min_value=2, max_value=3))
    n_levels = [draw(st.integers(min_value=2, max_value=50)) for _ in range(n_factors)]
    n_obs = draw(st.integers(min_value=50, max_value=2000))

    rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=2**32 - 1)))
    cats = [rng.integers(0, nl, size=n_obs, dtype=np.uint32) for nl in n_levels]
    categories = np.asfortranarray(np.column_stack(cats))
    y = rng.standard_normal(n_obs)
    return categories, y


class TestProperties:
    # Mathematical properties (residual orthogonality, demeaned == y - D*x,
    # solve() == Solver().solve()) are proptested with stronger, unguarded
    # oracles on the Rust side (properties.rs, property_gaps.rs). Kept here:
    # determinism through the binding, and pickle roundtrip (Python-only path).

    @given(data=random_fe_problem())
    @settings(
        max_examples=10, deadline=30000, suppress_health_check=[HealthCheck.too_slow]
    )
    def test_solver_determinism(self, data):
        """Same input solved twice gives identical result."""
        categories, y = data
        r1 = solve(categories, y)
        r2 = solve(categories, y)
        np.testing.assert_allclose(r1.x, r2.x, atol=1e-14)

    @every_preconditioner_map
    @given(data=random_fe_problem())
    @settings(
        max_examples=10, deadline=30000, suppress_health_check=[HealthCheck.too_slow]
    )
    def test_preconditioner_pickle_preserves_apply(self, data, precond):
        """Pickle roundtrip of preconditioner preserves apply()."""
        categories, y = data
        built = Solver(categories, preconditioner=precond).preconditioner

        x = np.random.randn(built.nrows)
        result_before = built.apply(x)

        built2 = pickle.loads(pickle.dumps(built))
        result_after = built2.apply(x)

        np.testing.assert_array_equal(result_before, result_after)
