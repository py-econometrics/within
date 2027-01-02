from __future__ import annotations

import pickle

import numpy as np
import pytest
from conftest import as_solver_categories
from within import (
    Effect,
    LsmrOptions,
    Preconditioner,
    PreconditionerConfig,
    Solver,
    solve,
)
from within._within import (
    ApproxCholConfig,
    ApproxSchurConfig,
    LocalSolverConfig,
    ScalingConfig,
    Schur,
    Staleness,
)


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


@pytest.fixture()
def solver_and_precond(problem):
    """Build a Schwarz Solver and extract its preconditioner."""
    cats, y = problem
    categories = as_solver_categories(cats)
    solver = Solver(categories, preconditioner=PreconditionerConfig.Additive())
    precond = solver.preconditioner
    return solver, precond, categories, y


class TestAdvancedConfigs:
    def test_preconditioner_config_additive_constructor(self):
        implicit = PreconditionerConfig.Additive()
        explicit = PreconditionerConfig.Additive(
            local_solver=LocalSolverConfig(),
        )

        assert implicit == explicit
        assert implicit != PreconditionerConfig.Diagonal()
        assert implicit.local_solver == LocalSolverConfig()

        with pytest.raises(TypeError):
            PreconditionerConfig.Additive(local_solver=None)

    def test_preconditioner_config_variant_introspection(self):
        # Each variant is a subclass of PreconditionerConfig, and Additive exposes its
        # fields as getters.
        off = PreconditionerConfig.Off()
        tuned = PreconditionerConfig.Additive(
            local_solver=LocalSolverConfig(dense_threshold=0),
        )

        assert isinstance(off, PreconditionerConfig)
        assert isinstance(tuned, PreconditionerConfig.Additive)
        assert not isinstance(off, PreconditionerConfig.Additive)
        assert tuned.local_solver.dense_threshold == 0

    def test_approx_chol_config_defaults(self):
        cfg = ApproxCholConfig()
        assert cfg.seed == 0
        assert cfg.split_merge == 2

    def test_approx_chol_config_custom(self):
        cfg = ApproxCholConfig(seed=42, split_merge=None)
        assert cfg.seed == 42
        assert cfg.split_merge is None

    @pytest.mark.parametrize(
        ("config", "other"),
        [
            (LsmrOptions, {"tol": 1e-6}),
            (ApproxCholConfig, {"seed": 1}),
            (ApproxSchurConfig, {"split": 2}),
            (ScalingConfig, {"on_failure": "error"}),
        ],
    )
    def test_configs_compare_and_hash_by_value(self, config, other):
        assert config() == config() and hash(config()) == hash(config())
        assert config(**other) != config()

    def test_equal_zero_tolerances_hash_alike(self):
        zero, negative = LsmrOptions(tol=0.0), LsmrOptions(tol=-0.0)
        assert zero == negative and hash(zero) == hash(negative)

    def test_schur_modes_compare_and_hash_by_value(self):
        default = Schur.approximate(ApproxSchurConfig())
        assert Schur.approximate() == default != Schur.exact()
        assert hash(Schur.approximate()) == hash(default)

    def test_approx_schur_config_defaults(self):
        cfg = ApproxSchurConfig()
        assert cfg.split == 1

    @pytest.mark.parametrize("split", [1, 2, 2**32 - 1])
    def test_approx_schur_config_nonzero_split(self, split):
        cfg = ApproxSchurConfig(split=split)
        assert cfg.split == split
        assert repr(Schur.approximate(cfg)) == f"Schur.approximate(split={split})"
        with pytest.raises(AttributeError):
            cfg.split = 0

    def test_schur_complement_defaults(self):
        sc = LocalSolverConfig()
        assert sc.dense_threshold == 24
        assert sc.max_linked == 64
        assert sc.approx_chol.seed == 0
        assert sc.approx_chol.split_merge == 2
        assert repr(sc.schur) == "Schur.approximate(split=1)"
        assert sc.scaling.on_failure == "warn"

    def test_schur_mode_spellings(self):
        # Omission and Schur.approximate() are the default; Schur.exact() is the
        # explicit opt-in — all three build and solve.
        rng = np.random.default_rng(7)
        cats = as_solver_categories(
            [rng.integers(0, 12, size=600), rng.integers(0, 9, size=600)]
        )
        y = rng.standard_normal(600)
        for schur in (None, Schur.approximate(), Schur.exact()):
            local = LocalSolverConfig(schur=schur)
            expected = Schur.approximate() if schur is None else schur
            assert repr(local.schur) == repr(expected)
            result = solve(
                cats,
                y,
                options=LsmrOptions(maxiter=2000),
                preconditioner=PreconditionerConfig.Additive(local_solver=local),
            )
            assert result.converged

    def test_schur_complement_solve(self, problem):
        cats, y = problem
        result = solve(
            as_solver_categories(cats),
            y,
            options=LsmrOptions(),
            preconditioner=PreconditionerConfig.Additive(
                local_solver=LocalSolverConfig()
            ),
        )
        assert result.converged


class TestFePreconditioner:
    def test_preconditioner_apply(self, solver_and_precond):
        solver, precond, categories, y = solver_and_precond
        x = np.random.randn(precond.nrows)
        result = precond.apply(x)
        assert result.shape == (precond.nrows,)
        assert np.all(np.isfinite(result))

    def test_preconditioner_apply_wrong_length_raises(self, solver_and_precond):
        solver, precond, categories, y = solver_and_precond
        x = np.random.randn(precond.nrows + 5)
        with pytest.raises(ValueError):
            precond.apply(x)

    def test_preconditioner_apply_wrong_dtype_raises(self, solver_and_precond):
        solver, precond, categories, y = solver_and_precond
        with pytest.raises(TypeError, match="x must be .* float64 .* dtype float32"):
            precond.apply(np.ones(precond.nrows, dtype=np.float32))

    def test_preconditioner_entries_follow_the_layout(self):
        """Term by term without the largest, levels ascending by label."""
        f = np.array([7, 3, 11, 3, 7, 7, 3, 11])
        largest = np.array([0, 1, 2, 2, 0, 1, 3, 3])
        h = np.array([5, 5, 2, 2, 2, 2, 2, 2])
        solver = Solver(
            as_solver_categories([f, largest, h]),
            preconditioner=PreconditionerConfig.Diagonal(),
        )
        # diag(S): a level's rows, less half the square of those it shares with each level of
        # `largest`, which all have two.
        schur = [3 - 1.5, 3 - 2.5, 2 - 1] + [6 - 5, 2 - 1]
        diagonal = solver.preconditioner.apply(np.ones(5))
        np.testing.assert_allclose(diagonal, 1 / np.array(schur))

    def test_preconditioner_repr_additive(self, solver_and_precond):
        solver, precond, categories, y = solver_and_precond
        assert "Additive" in repr(precond)

    def test_preconditioner_nrows_ncols_match_the_kept_factor(self, solver_and_precond):
        # The solve eliminates the last of the two 50-level factors; the map covers the first.
        solver, precond, categories, y = solver_and_precond
        assert precond.nrows == precond.ncols == solver.n_dofs - 50

    def test_preconditioner_constructor_roundtrip(self, solver_and_precond):
        solver, precond, categories, y = solver_and_precond
        data = pickle.dumps(precond)
        precond2 = pickle.loads(data)
        x = np.random.randn(precond.nrows)
        np.testing.assert_array_equal(precond.apply(x), precond2.apply(x))
        assert precond2.config == precond.config

    def test_preconditioner_exposes_requested_config(self, solver_and_precond):
        solver, precond, categories, y = solver_and_precond
        assert precond.config == PreconditionerConfig.Additive()

    def test_preconditioner_exposes_tuned_config(self, problem):
        cats, y = problem
        requested = PreconditionerConfig.Additive(
            local_solver=LocalSolverConfig(
                approx_chol=ApproxCholConfig(seed=41, split_merge=3),
                schur=Schur.approximate(ApproxSchurConfig(split=2)),
                dense_threshold=0,
                max_linked=0,
            ),
        )

        solver = Solver(as_solver_categories(cats), preconditioner=requested)
        precond = solver.preconditioner

        assert precond is not None
        actual = precond.config
        assert actual == requested
        assert isinstance(actual, PreconditionerConfig.Additive)
        assert actual.local_solver.approx_chol.seed == 41
        assert actual.local_solver.approx_chol.split_merge == 3
        assert repr(actual.local_solver.schur) == "Schur.approximate(split=2)"
        assert actual.local_solver.dense_threshold == 0
        assert actual.local_solver.max_linked == 0
        assert actual.local_solver.scaling.on_failure == "warn"

        restored = pickle.loads(pickle.dumps(precond))
        assert restored.config == requested
        vector = np.arange(precond.ncols, dtype=np.float64) + 0.25
        np.testing.assert_array_equal(restored.apply(vector), precond.apply(vector))
        expected = solver.solve(y)
        reused = Solver(as_solver_categories(cats), preconditioner=restored).solve(y)
        assert expected.converged and reused.converged
        np.testing.assert_allclose(reused.x, expected.x, rtol=0, atol=1e-9)

    def test_preconditioner_corrupt_bytes_raises(self):
        with pytest.raises(ValueError):
            Preconditioner(b"garbage")

    def test_preconditioner_apply_deterministic(self, solver_and_precond):
        solver, precond, categories, y = solver_and_precond
        x = np.random.randn(precond.nrows)
        r1 = precond.apply(x)
        r2 = precond.apply(x)
        np.testing.assert_array_equal(r1, r2)

    def test_preconditioner_repr_diagonal(self):
        categories = as_solver_categories(
            [np.array([0, 1, 0, 1, 2, 2]), np.array([0, 0, 1, 1, 0, 1])]
        )
        solver = Solver(categories, preconditioner=PreconditionerConfig.Diagonal())
        precond = solver.preconditioner

        assert precond is not None
        assert "Diagonal" in repr(precond)
        assert precond.config == PreconditionerConfig.Diagonal()

    def test_single_factor_diagonal_preconditioner_is_cached(self):
        categories = np.asfortranarray(
            np.array([[0], [1], [0], [2], [1]], dtype=np.uint32)
        )
        solver = Solver(categories, preconditioner=PreconditionerConfig.Diagonal())
        precond = solver.preconditioner

        # The solve eliminates the only factor, so the map has nothing left to cover.
        assert precond is not None
        assert precond.nrows == precond.ncols == 0


class TestAdaptive:
    """Binding surface only; escalation behaviour is covered in crates/within/tests/adaptive.rs."""

    def test_staleness_exposes_its_fields_and_rejects_invalid(self):
        assert (Staleness().window, Staleness().threshold) == (4, 0.7)
        assert Staleness(window=3, threshold=0.25) != Staleness()
        assert repr(Staleness()) == "Staleness(window=4, threshold=0.7)"
        # StalenessError must arrive as ValueError, not a bare RuntimeError.
        with pytest.raises(ValueError):
            Staleness(window=0)

    def test_adaptive_config_round_trips_through_getters(self):
        config = PreconditionerConfig.Adaptive(
            local_solver=LocalSolverConfig(dense_threshold=8),
            stall=Staleness(window=3, threshold=0.25),
        )
        assert isinstance(config, PreconditionerConfig)
        assert config.local_solver.dense_threshold == 8
        assert config.stall == Staleness(window=3, threshold=0.25)

    def test_solver_hands_out_the_tuned_ladder_before_escalating(self, problem):
        cats, _ = problem
        requested = PreconditionerConfig.Adaptive(
            local_solver=LocalSolverConfig(dense_threshold=8),
            stall=Staleness(window=3, threshold=0.25),
        )
        solver = Solver(as_solver_categories(cats), preconditioner=requested)
        assert solver.preconditioner.config == requested
        assert pickle.loads(pickle.dumps(solver.preconditioner)).config == requested

    def test_escalation_is_reachable_and_reported(self, problem):
        cats, y = problem
        solver = Solver(
            as_solver_categories(cats),
            preconditioner=PreconditionerConfig.Adaptive(
                stall=Staleness(window=1, threshold=0.0)
            ),
        )
        before = solver.preconditioner
        assert not solver.has_escalated
        assert solver.solve(y, LsmrOptions(tol=1e-10, maxiter=2000)).converged
        assert solver.has_escalated
        after = solver.preconditioner
        assert before.config == after.config
        assert (before.variant_name, after.variant_name) == ("Diagonal", "Additive")
        reused = Solver(as_solver_categories(cats), preconditioner=after)
        assert reused.preconditioner.variant_name == "Additive"
        assert not reused.has_escalated

    def test_deferred_build_warnings_surface_on_the_escalating_solve(self, recwarn):
        """The constructor cannot see them: the Schwarz build happens mid-solve."""
        # `g` is eliminated; the diagonal on `f`'s intercept and slope takes enough
        # iterations to stall.
        f = np.array([0, 1] * 6, np.uint32)
        g = np.array([0, 2, 4, 1, 3] * 2 + [0, 2], np.uint32)
        z = np.array([-2.0, 1.0, 1.0, -1.0, -1.0, 2.0, 0.5, -0.5, 1.5, -1.5, 3.0, 0.0])
        y = np.array([1.0, -2.0, 0.5, 3.0, -1.5, 2.5, -0.5, 1.0, 2.0, -3.0, 0.5, 1.5])
        effects = [Effect(f, True, [z]), Effect(g, True)]
        local_solver = LocalSolverConfig(scaling=ScalingConfig(max_iterations=0))
        options = LsmrOptions(tol=1e-12, maxiter=100)

        def unscalable(ws):
            return [w for w in ws if "dominance" in str(w.message)]

        Solver(
            effects,
            preconditioner=PreconditionerConfig.Additive(local_solver=local_solver),
        )
        assert unscalable(recwarn.list), "fixture no longer warns under Additive"

        recwarn.clear()
        solver = Solver(
            effects,
            preconditioner=PreconditionerConfig.Adaptive(
                local_solver=local_solver, stall=Staleness(window=1, threshold=0.0)
            ),
        )
        assert not unscalable(recwarn.list), "the build has not happened yet"

        recwarn.clear()
        solver.solve(y, options)
        assert solver.has_escalated
        assert len(unscalable(recwarn.list)) == 1

        recwarn.clear()
        solver.solve(y, options)
        assert not recwarn.list, "a built rung must not re-warn on later solves"
