"""Type stubs for the ``within._within`` Rust extension module.

This module is the compiled PyO3 bridge to the ``within`` Rust crate.
Most users should import from ``within`` directly rather than from
``within._within``.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

class PreconditionerConfig:
    """Preconditioner configuration for the LSMR solver.

    A tagged union: each variant is a subclass. Construct with ``Off()``,
    ``Diagonal()``, ``Additive(local_solver=...)``, or
    ``Adaptive(local_solver=..., stall=...)``. Instances
    compare by value and support ``match``/``case``.
    """

    class Off(PreconditionerConfig):
        """No preconditioner. Useful for debugging or well-conditioned problems."""

        def __init__(self) -> None: ...

    class Diagonal(PreconditionerConfig):
        """Diagonal/Jacobi preconditioner using ``diag(S)^{-1}``, ``S`` the Gramian of the
        system with the largest term partialled out."""

        def __init__(self) -> None: ...

    class Additive(PreconditionerConfig):
        """Additive Schwarz with a normalized local-solver configuration."""

        local_solver: LocalSolverConfig
        def __init__(
            self,
            local_solver: LocalSolverConfig = ...,
        ) -> None: ...

    class Adaptive(PreconditionerConfig):
        """Diagonal first, escalating to additive Schwarz on a stalled contraction.

        The factorization is built only at the moment of escalation, so a design
        whose diagonal solve never stalls never pays to construct it. A build
        error therefore surfaces from :meth:`Solver.solve`, not the constructor.
        """

        local_solver: LocalSolverConfig
        stall: Staleness
        def __init__(
            self,
            local_solver: LocalSolverConfig = ...,
            stall: Staleness = ...,
        ) -> None: ...

class Staleness:
    """Escalates after ``window`` consecutive contraction ratios exceed ``threshold``.

    Defaults to ``window=4``, ``threshold=0.7``. Raises ``ValueError`` for a zero
    window or a threshold outside ``[0, 1)``.
    """

    @property
    def window(self) -> int: ...
    @property
    def threshold(self) -> float: ...
    def __init__(
        self,
        window: int | None = None,
        threshold: float | None = None,
    ) -> None: ...
    def __repr__(self) -> str: ...

class LsmrOptions:
    """Modified LSMR solver configuration.

    Uses Modified Golub-Kahan bidiagonalization to solve the rectangular
    least-squares problem directly. The preconditioner ``M ≈ A^T A`` is
    applied as a single ``M^{-1}`` solve per iteration — no square-root
    factorization needed.

    Attributes:
        tol: Convergence tolerance, finite and nonnegative. Default ``1e-9``.
        maxiter: Maximum number of iterations. Default ``1000``.
        local_size: Number of past ``v`` vectors to reorthogonalize against
            via windowed modified Gram-Schmidt. ``None`` (default) disables —
            the short recurrence runs alone. ``5..20`` is cheap insurance
            for ill-conditioned problems where rounding causes the
            bidiagonalization to lose orthogonality and convergence to
            stall. Memory cost is up to ``2 * local_size`` doubles
            per kept unknown (see :class:`Preconditioner`) and column,
            preconditioned or not. Columns of a batch solved together
            count blocks of vectors.
    """

    @property
    def tol(self) -> float: ...
    @property
    def maxiter(self) -> int: ...
    @property
    def local_size(self) -> int | None: ...
    def __init__(
        self,
        tol: float = 1e-9,
        maxiter: int = 1000,
        local_size: int | None = None,
    ) -> None: ...

class UnidentifiedDirection:
    """A per-level design direction the data cannot identify.

    Attributes:
        term: Index into the design's term list.
        level: Caller-visible factor label.
        column: Column within the term's per-level block — intercept first
            (when present), then slopes in declaration order.
    """

    @property
    def term(self) -> int: ...
    @property
    def level(self) -> int: ...
    @property
    def column(self) -> int: ...

class CoefficientLayout:
    """Where each coefficient sits along the first axis of ``SolveResult.x``, and of a
    ``start``. The methods raise ``IndexError`` on an out-of-range coordinate.

    Equal layouts have the same terms, each with the same levels, intercept and number of
    slopes. Which covariates the slopes multiply is not compared.
    """

    @property
    def n_dofs(self) -> int: ...
    @property
    def n_terms(self) -> int: ...
    def n_levels(self, term: int) -> int: ...
    def n_columns(self, term: int) -> int: ...
    def labels(self, term: int) -> NDArray[np.uint32]:
        """The labels of the term's levels, ascending."""
        ...
    def slots(self, term: int, column: int) -> slice:
        """The column's slice of ``x``, one entry for each of ``labels(term)``."""
        ...
    def index(self, term: int, level: int, column: int) -> int:
        """The index of one coefficient; ``level`` is the caller's label."""
        ...
    def address(self, index: int) -> tuple[int, int, int]:
        """The ``(term, level, column)`` at an index, the inverse of ``index``."""
        ...

class SolveResult:
    """Result of a fixed-effects solve.

    With a 2-D ``y``, ``stop``, ``backward_error``, ``converged``, ``iterations`` and
    ``residual`` are arrays with one entry for each column, and ``x`` and ``demeaned`` are
    column-major. ``np.all(result.converged)`` checks a result for either ``y``.

    Attributes:
        x: Fixed-effect coefficients, shape ``(n_dofs,)`` or ``(n_dofs, k)``. Term by
            term, each one's columns in turn, ``[intercept?, slopes...]``, and a
            column's levels ascending by label; ``layout`` says where each
            sits. Slots for unidentified directions hold the
            minimal-norm value ``0``, never NaN. Determined only up to shifts
            between terms that change no fitted value: which ``x`` is returned
            can depend on the preconditioner and the start, and change between
            versions.
        unidentified: Per-level directions the data cannot identify, as
            :class:`UnidentifiedDirection` records, the same for every response.
        layout: Translation between an address and its index along ``x``'s first axis.
        demeaned: Response vector after subtracting estimated fixed effects,
            in the shape of ``y``.
        stop: Why the solve ended, on the reduced, weighted system LSMR
            iterates on:

            - ``"converged"``: a measured backward error within ``tol``, or a
              measured residual ``||r|| <= tol * ||b||``; ``backward_error``
              is then NaN.
            - ``"exact"``: nothing to solve for, as the right-hand side or the
              start's residual is exactly zero.
            - ``"iteration_limit"``: ``maxiter`` came first.
            - ``"floor"``: LSMR's estimate met ``tol`` and the measurement did
              not: after the last restart too, or where the preconditioner
              hides all that is left. Or the residual is not finite.
            - ``"start_refuted"``: the solution met ``tol``, but fits worse
              than zero does or does not give its ``demeaned``. Solve again
              without the start.
            - ``"interrupted"``: the ``timeout`` of ``control`` came first. Go on
              with ``x`` as ``start``, best under a stronger preconditioner
              or a longer ``timeout``: each solve builds its search space
              anew, so many short ones can take far more iterations than a
              long one.
        backward_error: The measured backward error ``||A'r|| / (nu ||r||)``,
            with ``nu`` at most the norm of ``A``: how far a solve that did
            not converge is from ``tol``; one cut off before LSMR asked for an
            audit can lie within it, and a converged one above it only by
            rounding. NaN where the residual alone met
            ``tol``, at ``"exact"`` and ``"start_refuted"``, or where it
            overflowed.
        converged: Whether ``stop`` is ``"converged"`` or ``"exact"``.
        iterations: Total number of LSMR iterations performed.
        residual: Relative normal-equation residual of the system LSMR
            iterates on, the largest term partialled out: usually the LSMR
            recurrence's estimate, free at every iteration; after a final
            refuted audit, or at a start with no gradient in the
            preconditioner's metric (then unpreconditioned), a measured value;
            NaN where the measured residual is not finite, or where a timeout
            came before there was one under the preconditioner in use. It bounds
            ``backward_error`` in neither direction and can differ from it by
            large factors. An ``Adaptive`` hand-off is rebased
            onto the original response, so the escalating solve reports on the
            same footing as a cold one.
    """

    @property
    def x(self) -> NDArray[np.float64]: ...
    @property
    def unidentified(self) -> list[UnidentifiedDirection]: ...
    @property
    def layout(self) -> CoefficientLayout: ...
    @property
    def demeaned(self) -> NDArray[np.float64]: ...
    @property
    def stop(self) -> str | Any: ...
    @property
    def backward_error(self) -> float | Any: ...
    @property
    def converged(self) -> bool | Any: ...
    @property
    def iterations(self) -> int | Any: ...
    @property
    def residual(self) -> float | Any: ...

class Effect:
    """One factor's effect: level codes, an optional intercept, and slope covariates.

    Rescale extreme slopes: the README gives the range the solver takes.
    """

    def __init__(
        self,
        levels: NDArray[np.uint32],
        intercept: bool,
        slopes: list[NDArray[np.float64]] | None = None,
    ) -> None: ...

class Design:
    """Persistent fixed-effects design.

    Constructs and owns the native observation storage for reuse across solvers.
    """

    def __init__(
        self,
        design: Design | NDArray[np.uint32] | list[Effect],
        threads: int | None = None,
    ) -> None:
        """Build the design on ``threads`` threads; see :func:`solve`."""
        ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_dofs(self) -> int: ...
    @property
    def layout(self) -> CoefficientLayout:
        """The layout of every solve's ``x`` on this design, and of its ``start``."""
        ...

class Timings:
    """Seconds each part took, summed over the calls a :class:`Control` was passed to.

    ``setup`` holds the ``preconditioner`` built in it; ``solve`` holds ``lsmr``
    and the ``preconditioner`` an ``Adaptive`` solve builds when it stalls.
    """

    @property
    def setup(self) -> float: ...
    @property
    def preconditioner(self) -> float: ...
    @property
    def solve(self) -> float: ...
    @property
    def lsmr(self) -> float: ...

class History:
    """How each response converged: one entry for each iteration of each, by response.

    The errors are LSMR's own estimates. They tell when to measure the solution, and
    only what is measured must meet ``tol``: the last ones may lie above it.
    """

    @property
    def response(self) -> NDArray[np.int64]:
        """The column of ``y``."""
    @property
    def iteration(self) -> NDArray[np.int64]:
        """The response's iterations so far, this one included.

        Numbers repeat where it goes back to an earlier solution after an overflow or
        where the preconditioner shows indefinite, and one is left out where a step
        breaks down on the response alone, which leaves no estimate.
        """
    @property
    def relative_residual(self) -> NDArray[np.float64]:
        """Weighted norm of the residual over that of ``y`` without its largest term.

        That term is partialled out first; where it has an intercept, the mean of ``y``
        does not count. The ratio stays large where the effects cannot explain ``y``.
        """
    @property
    def backward_error(self) -> NDArray[np.float64]:
        """How far the normal equations are from solved.

        It jumps where an ``Adaptive`` solve changes its preconditioner, and is
        ``inf`` where it means nothing, as at a zero residual.
        """

class Control:
    """Stops the calls it is passed to, times them and keeps how they converged.

    Args:
        timeout: Seconds after which a call stops; each call has its own. A
            solve returns what it has, each response still running with its last
            ``x`` and ``stop`` at ``"interrupted"``, and a setup raises
            ``TimeoutError``. No stop ends a call's wait for another on the same
            thread pool.
        history: Whether to keep a :class:`History`, about 32 bytes for each
            iteration of each response.
    """

    def __init__(self, timeout: float | None = None, history: bool = False) -> None: ...
    @property
    def timings(self) -> Timings: ...
    @property
    def history(self) -> History | None:
        """The iterations so far, or ``None`` without ``history=True``.

        Those of a later call follow for each response, so pass each call its own
        ``Control`` to tell them apart. Each read copies them.
        """

def solve(
    design: Design | NDArray[np.uint32] | list[Effect],
    y: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
    options: LsmrOptions | None = None,
    preconditioner: (PreconditionerConfig | Preconditioner | None) = None,
    threads: int | None = None,
    *,
    start: NDArray[np.float64] | None = None,
    control: Control | None = None,
) -> SolveResult:
    """Solve fixed-effects normal equations for one response vector or several.

    Computes the fixed-effect coefficients by solving the normal equations
    ``D^T W D x = D^T W y`` where ``D`` is the dummy-variable design matrix
    implied by ``categories`` and ``W`` is the diagonal weight matrix.

    The columns of a 2-D ``y`` are solved in groups of one to eight. Columns of a
    group take fewer iterations on hard problems, and a column's result depends on
    the others, within ``tol``.

    Args:
        design: A persistent :class:`Design`, a ``(n_obs, n_factors)``
            ``uint32`` array of factor assignments (F-contiguous for best
            performance; a ``UserWarning`` is emitted otherwise), or a list of
            :class:`Effect` terms.
        y: Response vector, shape ``(n_obs,)``, or one for each column, shape
            ``(n_obs, k)``; dtype ``float64``. A C-order matrix is copied on every call.
        weights: Observation weights, shape ``(n_obs,)``, dtype ``float64``.
            Default: unit weights (unweighted).
        options: LSMR solver tuning. Pass ``LsmrOptions(...)`` to override
            defaults. Default: ``LsmrOptions(tol=1e-9, maxiter=1000)``.
        preconditioner: Controls preconditioning. Accepted forms:
            ``None`` (the default) is ``PreconditionerConfig.Adaptive()``,
            which starts on the diagonal and escalates to additive Schwarz on
            a stalled contraction; pass ``Adaptive(...)`` to tune it.
            ``PreconditionerConfig.Off()`` disables it.
            ``PreconditionerConfig.Diagonal()`` uses diagonal/Jacobi scaling.
            ``PreconditionerConfig.Additive(...)`` overrides the local-solver
            settings. A previously-built ``Preconditioner`` instance
            reuses an existing factorisation. Rebuild one that was built while
            whole levels had zero weight if they have weight now: the solve can
            end with ``converged=False``.
        threads: Run on a pool of this many threads, built on first use and
            kept for later calls with the same count; a count above the
            available parallelism runs on that many. Default: the global Rayon
            pool, or one like it kept for later calls, in a forked child or
            where the OS once refused the global one its threads. Without a
            ``timeout``, the result is the same at any count.
        start: Coefficients to start from in place of zero, laid out as ``SolveResult.x``
            (see ``Design.layout``), with a column for each of ``y``'s: those of any solve
            on the same design, whatever its weights and preconditioner. ``tol``
            stays relative to ``y``, but an early stop can end further from the
            exact fit than a solve from zero; tighten ``tol`` where that matters.
            From a poor start the solve can fail to converge: where it ends
            unconverged, other than at a ``timeout``, solve again without it.
        control: Stops the call, times it and keeps how it converged.

    Returns:
        A ``SolveResult`` with coefficients, demeaned response and convergence info.

    Raises:
        ValueError: If dimensions or values are inconsistent.
        TypeError: If an argument has the wrong type or dtype.
        RuntimeError: If the solve fails at runtime (a subdomain solve
            diverges, the iteration overflows, or a thread pool cannot be created).
        TimeoutError: Past the ``timeout`` of ``control`` before the solve itself starts.

    Example::

        import numpy as np
        import within

        categories = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint32)
        y = np.array([1.0, 2.0, 3.0, 4.0])
        result = within.solve(categories, y)
        print(result.x)         # fixed-effect coefficients
        print(result.converged) # True
    """
    ...

class Preconditioner:
    """Pre-built fixed-effects preconditioner.

    Built once per design, at construction or (under ``Adaptive``) at
    escalation, and reused across solves via the persistent
    :class:`Solver`. Pickleable for offline construction; can also be
    deserialised manually via ``Preconditioner(bytes_payload)`` (the same
    payload produced by ``__reduce__`` / ``pickle.dumps``).

    It acts on the kept unknowns, those left after the largest term is
    eliminated: the one with the most coefficients, on a tie the last.
    ``nrows`` and ``ncols`` count them, and there are fewer than the design's
    ``n_dofs``. They come in the order of ``SolveResult.x``, but in a term with
    slopes a level's entries are combinations of its coefficients, not one
    each. Which term is eliminated and how slopes combine can change between
    versions.
    """

    def __init__(self, data: bytes) -> None: ...
    def apply(
        self, x: NDArray[np.float64], threads: int | None = None
    ) -> NDArray[np.float64]:
        """Apply the preconditioner: ``y = M⁻¹ x``; ``threads`` as in :func:`solve`.

        ``x`` has one entry per kept unknown (``nrows``), not ``n_dofs``.
        """
        ...
    @property
    def nrows(self) -> int: ...
    @property
    def ncols(self) -> int: ...
    @property
    def variant_name(self) -> str:
        """The map that was built: ``"Diagonal"`` or ``"Additive"``.

        Under ``Adaptive``, ``config`` is the same for both.
        """
        ...
    @property
    def config(self) -> PreconditionerConfig: ...
    def __repr__(self) -> str: ...
    def __reduce__(self) -> tuple: ...

class Solver:
    """Persistent solver with cached preconditioner.

    Build once with the design matrix; call :meth:`solve` repeatedly with
    different responses.
    """

    def __init__(
        self,
        design: Design | NDArray[np.uint32] | list[Effect],
        weights: NDArray[np.float64] | None = None,
        preconditioner: (PreconditionerConfig | Preconditioner | None) = None,
        threads: int | None = None,
        *,
        control: Control | None = None,
    ) -> None:
        """Build the design and preconditioner on ``threads`` threads; see :func:`solve`."""
        ...
    def solve(
        self,
        y: NDArray[np.float64],
        options: LsmrOptions | None = None,
        threads: int | None = None,
        *,
        start: NDArray[np.float64] | None = None,
        control: Control | None = None,
    ) -> SolveResult:
        """Solve for one response vector or several, as :func:`solve` does."""
        ...
    @property
    def preconditioner(self) -> Preconditioner | None:
        """The preconditioner in use, for serialization or reuse.

        Under ``Adaptive`` this is the Schwarz map once built, and before that
        the diagonal, which escalates when reused.
        """
        ...
    @property
    def has_escalated(self) -> bool:
        """Whether an ``Adaptive`` solve has handed off to Schwarz."""
        ...
    @property
    def n_dofs(self) -> int: ...
    @property
    def n_obs(self) -> int: ...

# ---------------------------------------------------------------------------
# Local solver configuration (advanced)
# ---------------------------------------------------------------------------

class ApproxCholConfig:
    """Configuration for approximate Cholesky factorization.

    Each edge is split into ``split_merge`` copies. More copies give a denser,
    more accurate factor; ``None`` disables splitting.
    """

    @property
    def seed(self) -> int: ...
    @property
    def split_merge(self) -> int | None: ...
    def __init__(self, seed: int = 0, split_merge: int | None = 2) -> None: ...

class ApproxSchurConfig:
    """Configuration for approximate Schur complement via clique-tree sampling.

    The sampler draws from ``ApproxCholConfig.seed``.
    """

    @property
    def split(self) -> int: ...
    def __init__(self, split: int = 1) -> None: ...

class Schur:
    """Schur-complement reduction mode for :class:`LocalSolverConfig`.

    Omitting ``schur`` on ``LocalSolverConfig`` uses the library default
    (approximate); use these static constructors to request a specific mode.
    """

    @staticmethod
    def approximate(config: ApproxSchurConfig | None = None) -> Schur: ...
    @staticmethod
    def exact() -> Schur: ...

class ScalingConfig:
    """Certification policy for the diagonal scaling of signed components.

    ``tolerance`` lies in ``[0, 1)``.
    ``on_failure`` is ``"warn"`` (clamp residual deficits — preconditioner
    quality only — and emit a ``UserWarning``) or ``"error"`` (fail the build).
    """

    @property
    def tolerance(self) -> float: ...
    @property
    def max_iterations(self) -> int: ...
    @property
    def on_failure(self) -> str: ...
    def __init__(
        self,
        tolerance: float | None = None,
        max_iterations: int | None = None,
        on_failure: str | None = None,
    ) -> None: ...

class LocalSolverConfig:
    """Local solver: Schur reduction + approximate Cholesky.

    Omit ``schur`` for the library default (approximate Schur); pass
    ``Schur.exact()`` for the exact complement.

    Where intercepts and slopes of several levels nearly cancel, Schwarz solves these
    together: whole levels, an eighth as many as ``max_linked`` (default 64), and then up to
    ``max_linked`` of their unknowns; ``0`` turns this off. With several slopes per effect, 128
    can save iterations. Setup time then grows with its square, and memory is at most about
    8 bytes times ``max_linked`` for each unknown.
    """

    @property
    def approx_chol(self) -> ApproxCholConfig: ...
    @property
    def schur(self) -> Schur: ...
    @property
    def dense_threshold(self) -> int: ...
    @property
    def scaling(self) -> ScalingConfig: ...
    @property
    def max_linked(self) -> int: ...
    def __init__(
        self,
        approx_chol: ApproxCholConfig | None = None,
        schur: Schur | None = None,
        dense_threshold: int | None = None,
        scaling: ScalingConfig | None = None,
        max_linked: int | None = None,
    ) -> None: ...
