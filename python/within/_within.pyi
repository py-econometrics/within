"""Type stubs for the ``within._within`` Rust extension module.

This module is the compiled PyO3 bridge to the ``within`` Rust crate.
Most users should import from ``within`` directly rather than from
``within._within``.
"""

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
        tol: Convergence tolerance. Default ``1e-9``.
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

class Control:
    """What stops a call, and what each part of it took.

    Pass it as ``control=`` and read :attr:`timings` after, or from another thread
    while the call runs::

        control = within.Control(timeout=60)
        result = within.solve(categories, y, control=control)
        control.timings["lsmr"]

    Args:
        timeout: Seconds a call may take; past them it stops at its next check and
            raises ``TimeoutError``. Each call has them anew. Default: no limit.

    Attributes:
        timings: Seconds per part, by name, in the order the parts first ran, over all
            calls it was passed to; a call that stopped or failed keeps what it took.
            ``within`` is a whole :func:`solve` or :func:`solve_batch`; ``setup`` holds
            ``design`` and ``diagonal`` or ``schwarz``; ``solve`` holds ``rhs``,
            ``lsmr`` and ``fit``, and an ``escalation`` that builds ``schwarz``. Parts
            hold others, so they do not add up to the call; columns that run at once
            count once.
    """

    def __init__(self, timeout: float | None = None) -> None: ...
    @property
    def timeout(self) -> float | None: ...
    @property
    def timings(self) -> dict[str, float]: ...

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
    """Translate a ``(term, level, column)`` coefficient address to its flat
    ``SolveResult.x`` index and back, so callers need not reconstruct the
    term-major offset formula.

    ``n_levels``, ``n_columns``, ``index``, and ``address`` raise ``IndexError``
    on an out-of-range coordinate rather than returning a wrong value.
    """

    def n_dofs(self) -> int: ...
    def n_terms(self) -> int: ...
    def n_levels(self, term: int) -> int: ...
    def n_columns(self, term: int) -> int: ...
    def index(self, term: int, level: int, column: int) -> int: ...
    def address(self, index: int) -> tuple[int, int, int]: ...

class SolveResult:
    """Result of a single fixed-effects solve.

    Attributes:
        x: Fixed-effect coefficients, shape ``(n_dofs,)``. Term-major by
            compact level position ``p``: coefficient column ``c`` sits at
            ``term_offset + c * n_levels + p``, with columns ordered
            ``[intercept?, slopes...]``. Use ``layout`` to translate caller
            labels to these slots. Slots for unidentified directions hold the
            minimal-norm value ``0``, never NaN.
        unidentified: Per-level directions the data cannot identify, as
            :class:`UnidentifiedDirection` records.
        layout: Address <-> flat-``x``-index translation for the coefficients.
        demeaned: Response vector after subtracting estimated fixed effects,
            shape ``(n_obs,)``.
        converged: Whether the solve stopped certified: on the reduced, weighted
            system LSMR iterates on, a measured residual ``||r|| <= tol * ||b||``
            or backward error within ``tol``; or nothing to do (a zero
            right-hand side, a start its audit certifies).
            ``False`` at the iteration limit and on a stop its audits refuted,
            however small ``residual`` reads.
        iterations: Total number of LSMR iterations performed.
        residual: Relative normal-equation residual of the system LSMR
            iterates on, the largest term partialled out: usually the LSMR
            recurrence's estimate, free at every iteration; after a final
            refuted audit, or at a start with no gradient in the
            preconditioner's metric (then unpreconditioned), a measured value;
            NaN where the measured residual is not finite. It is not the
            certified quantity and bounds it in neither direction; in the
            preconditioner's metric it can differ from
            the unpreconditioned value by large factors. ``converged`` says
            whether the tolerance was met. An ``Adaptive`` hand-off is rebased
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
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def residual(self) -> float: ...

class BatchSolveResult:
    """Result of a batch solve across multiple response vectors.

    Per-RHS fields are lists of length ``k`` (one entry per column of ``Y``).

    Attributes:
        x: Fixed-effect coefficients, shape ``(n_dofs, k)`` (column-major).
            Slots for unidentified directions hold the minimal-norm value
            ``0``, never NaN.
        unidentified: Per-level directions the data cannot identify, as
            :class:`UnidentifiedDirection` records; shared across all RHS.
        layout: Address <-> flat-``x``-index translation for the coefficients.
        demeaned: Demeaned responses, shape ``(n_obs, k)`` (column-major).
        converged: Whether each RHS stopped certified (see ``SolveResult.converged``).
        iterations: Total LSMR iterations for each RHS.
        residual: Per-RHS relative normal-equation residual estimate
            (see ``SolveResult.residual``).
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
    def converged(self) -> list[bool]: ...
    @property
    def iterations(self) -> list[int]: ...
    @property
    def residual(self) -> list[float]: ...

class Effect:
    """One factor's effect: level codes, an optional intercept, and slope covariates.

    Rescale extreme slopes: the README gives the range the solver takes.
    """

    def __init__(
        self,
        levels: NDArray[np.uint32],
        intercept: bool,
        slopes: list[NDArray[np.float64]] | None = None,
        name: str | None = None,
    ) -> None:
        """``name`` names the term where a log reports it."""
        ...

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

def solve(
    design: Design | NDArray[np.uint32] | list[Effect],
    y: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
    options: LsmrOptions | None = None,
    preconditioner: (PreconditionerConfig | Preconditioner | None) = None,
    threads: int | None = None,
    control: Control | None = None,
) -> SolveResult:
    """Solve fixed-effects normal equations for a single response vector.

    Computes the fixed-effect coefficients by solving the normal equations
    ``D^T W D x = D^T W y`` where ``D`` is the dummy-variable design matrix
    implied by ``categories`` and ``W`` is the diagonal weight matrix.

    Args:
        design: A persistent :class:`Design`, a ``(n_obs, n_factors)``
            ``uint32`` array of factor assignments (F-contiguous for best
            performance; a ``UserWarning`` is emitted otherwise), or a list of
            :class:`Effect` terms.
        y: Response vector, shape ``(n_obs,)``, dtype ``float64``.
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
            pool. The result is the same at any count.
        control: A :class:`Control`: its timeout stops the call, and it hears what
            each part took. Ctrl-C stops a call with or without one and raises
            ``KeyboardInterrupt``.

    The call logs to the ``within`` logger at its level: the design and its
    unidentified directions, the preconditioner's build, and each solve. At
    ``INFO`` on a console, with ``tqdm`` installed, each step draws a bar.

    Returns:
        A ``SolveResult`` with coefficients, demeaned response and convergence
        info.

    Raises:
        ValueError: If dimensions or values are inconsistent.
        TypeError: If an argument has the wrong type or dtype.
        RuntimeError: If the solve fails at runtime (a subdomain solve
            diverges, the iteration overflows, or a thread pool cannot be created).
        TimeoutError: If ``control``'s timeout passed before the call finished.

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

def solve_batch(
    design: Design | NDArray[np.uint32] | list[Effect],
    Y: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
    options: LsmrOptions | None = None,
    preconditioner: (PreconditionerConfig | Preconditioner | None) = None,
    threads: int | None = None,
    control: Control | None = None,
) -> BatchSolveResult:
    """Solve fixed-effects normal equations for multiple response vectors.

    Solves each column of ``Y`` to the tolerance :func:`solve` meets, with one setup
    phase (preconditioner construction) for all. Columns solved together share Krylov
    spaces, which takes hard problems fewer iterations. So a column's result depends
    on the others, within ``tol``, but not on ``threads``.

    Args:
        design: A persistent :class:`Design`, a ``(n_obs, n_factors)``
            ``uint32`` array of factor assignments (F-contiguous for best
            performance; a ``UserWarning`` is emitted otherwise), or a list of
            :class:`Effect` terms.
        Y: Response matrix, shape ``(n_obs, k)``, dtype ``float64``. Each column
            is a separate response vector. Pass it
            F-contiguous: a C-order array with several columns is copied in full
            on every call, so convert it once if you reuse it.
        weights: Observation weights. Default: unit weights.
        options: LSMR solver tuning. Default: ``LsmrOptions(tol=1e-9, maxiter=1000)``.
        preconditioner: Preconditioner configuration; see :func:`solve` for the
            accepted forms.
        threads: Thread count; see :func:`solve`.
        control: What stops the call and times its parts; see :func:`solve`.

    Returns:
        A ``BatchSolveResult`` with stacked coefficients and per-RHS metadata.

    Raises:
        ValueError: If dimensions or values are inconsistent.
        TypeError: If an argument has the wrong type or dtype.
        RuntimeError: If the solve fails at runtime (a subdomain solve
            diverges, the iteration overflows, or a thread pool cannot be created).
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
    eliminated: ``nrows`` and ``ncols`` count them, and there are fewer than
    the design's ``n_dofs``.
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
    def config(self) -> PreconditionerConfig: ...
    @property
    def build_duration_seconds(self) -> float: ...
    def __repr__(self) -> str: ...
    def __reduce__(self) -> tuple: ...

class Solver:
    """Persistent solver with cached preconditioner.

    Build once with the design matrix; call :meth:`solve` or
    :meth:`solve_batch` repeatedly with different response vectors.
    """

    def __init__(
        self,
        design: Design | NDArray[np.uint32] | list[Effect],
        weights: NDArray[np.float64] | None = None,
        preconditioner: (PreconditionerConfig | Preconditioner | None) = None,
        threads: int | None = None,
        control: Control | None = None,
    ) -> None:
        """Build the design and preconditioner on ``threads`` threads, under
        ``control``, logging as :func:`solve` does."""
        ...
    def solve(
        self,
        y: NDArray[np.float64],
        options: LsmrOptions | None = None,
        threads: int | None = None,
        control: Control | None = None,
    ) -> SolveResult:
        """Solve for a single response vector with the given LSMR tuning; ``threads`` and
        ``control`` as in :func:`solve`."""
        ...
    def solve_batch(
        self,
        Y: NDArray[np.float64],
        options: LsmrOptions | None = None,
        threads: int | None = None,
        control: Control | None = None,
    ) -> BatchSolveResult:
        """Solve for multiple response vectors, as :func:`solve_batch` does; ``threads`` and
        ``control`` as in :func:`solve`."""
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
    """Configuration for approximate Cholesky factorization."""

    @property
    def seed(self) -> int: ...
    @property
    def split_merge(self) -> int | None: ...
    def __init__(self, seed: int = 0, split_merge: int | None = None) -> None: ...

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
    """

    @property
    def approx_chol(self) -> ApproxCholConfig: ...
    @property
    def schur(self) -> Schur: ...
    @property
    def dense_threshold(self) -> int: ...
    @property
    def scaling(self) -> ScalingConfig: ...
    def __init__(
        self,
        approx_chol: ApproxCholConfig | None = None,
        schur: Schur | None = None,
        dense_threshold: int | None = None,
        scaling: ScalingConfig | None = None,
    ) -> None: ...
