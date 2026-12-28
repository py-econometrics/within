"""High-performance fixed-effects solver for econometric panel data.

``within`` solves the normal equations arising from multi-way fixed-effect
models (D^T W D x = D^T W y) using modified LSMR, preconditioned by default
with a diagonal that escalates to a domain-decomposition (Schwarz)
preconditioner on a stalled contraction. The heavy lifting is done in Rust;
this package provides the Python API.

Quick start::

    import numpy as np
    import within

    # Two factors, four observations
    categories = np.array(
        [[0, 0],
         [0, 1],
         [1, 0],
         [1, 1]],
        dtype=np.uint32,
    )
    y = np.array([1.0, 2.0, 3.0, 4.0])

    result = within.solve(categories, y)
    print(result.x)         # fixed-effect coefficients
    print(result.converged) # True

For repeated solves on the same panel structure, use the persistent
``Design`` and ``Solver`` classes to reuse design preprocessing and amortise
the preconditioner setup::

    design = within.Design(categories)
    solver = within.Solver(design)
    r1 = solver.solve(y1)
    r2 = solver.solve(y2)

Two-tier public API:

- The top-level ``within`` namespace exposes the call-site essentials
  (``solve``, ``Design``, ``Solver``, ``Control``, ``LsmrOptions``,
  ``PreconditionerConfig``, ``Preconditioner``).
- :mod:`within.config` re-exports the advanced configuration objects
  (``LocalSolverConfig``, ``ApproxCholConfig``, ``ApproxSchurConfig``,
  ``ScalingConfig``, ``Schur``, ``Staleness``).

Threads: every heavy call takes ``threads=``, the size of the pool it runs on;
the default is the global Rayon pool.

Thread safety: the heavy work runs with the interpreter detached and reads the
caller's arrays in place. As with NumPy itself, an input array must not be
mutated from another thread while a ``within`` call is reading it.

Reproducibility: a solve returns the same bits at any thread count, run after
run. Repeated solves on one ``Solver`` with ``PreconditionerConfig.Adaptive``
agree in fitted values, not necessarily in raw coefficients.

For Rust-level internals, build the API docs with ``cargo doc --open``.
"""

from within._within import (
    BatchSolveResult,
    CoefficientLayout,
    Control,
    Design,
    Effect,
    LsmrOptions,
    Preconditioner,
    PreconditionerConfig,
    SolveResult,
    Solver,
    UnidentifiedDirection,
    solve,
    solve_batch,
)
from within._control import History, Timings
from within import config  # noqa: F401 — expose submodule on `within.config`

__all__ = [
    "BatchSolveResult",
    "CoefficientLayout",
    "Control",
    "Design",
    "Effect",
    "History",
    "LsmrOptions",
    "Preconditioner",
    "PreconditionerConfig",
    "SolveResult",
    "Solver",
    "Timings",
    "UnidentifiedDirection",
    "solve",
    "solve_batch",
    "config",
]
