# within-py

`within-py` provides Python bindings to high-performance solvers for projecting out high-dimensional fixed effects from regression problems from the [`within` Rust crate](https://crates.io/crates/within).

By the Frisch-Waugh-Lovell theorem, estimating a regression of the form *y = Xβ + Dα + ε* reduces to a sequence of least-squares projections, one for y and one for each column of X, followed by a cheap regression fit on the resulting residuals. The projection step of solving the normal equations *D'Dx = D'z* is the computational bottleneck, which is the problem `within` is designed to solve.

`within`'s solvers are tailored to the structure of fixed effects problems, which can be represented as a graph (as first noted by Correia, 2016). Concretely, `within` uses modified LSMR with a domain decomposition (Schwarz) preconditioner, backed by approximate Cholesky local solvers (Gao et al, 2025).

## Installation

You can install Python bindings from PyPi by running 

```bash
pip install within_py
```

## Python Quickstart

`within`'s main user-facing function is `solve`. Provide a 2-D `uint32` array of category codes (one column per fixed-effect factor) and a response vector `y`. The solver finds x in the normal equations **D'D x = D'y**, where D is the sparse categorical design matrix.

```python
from within import PreconditionerConfig, solve, solve_batch
import numpy as np

np.random.seed(1)
n = 100_000
fe = np.asfortranarray(np.column_stack([
    np.random.randint(0, 500, n).astype(np.uint32),
    np.random.randint(0, 200, n).astype(np.uint32),
]))
y = np.random.randn(n)

result = solve(fe, y)                          # LSMR + the adaptive ladder
result = solve(fe, y, weights=np.ones(n))      # weighted solve
result = solve(fe, y, preconditioner=PreconditionerConfig.Diagonal())
```

### FWL regression example

```python
beta_true = np.array([1.0, -2.0, 0.5])
X = np.random.randn(n, 3)
y = X @ beta_true + np.random.randn(n)

Y = np.asfortranarray(np.column_stack([y, X]))  # F-contiguous: solve_batch needs no copy of it
result = solve_batch(fe, Y)
y_tilde, X_tilde = result.demeaned[:, 0], result.demeaned[:, 1:]
beta_hat = np.linalg.lstsq(X_tilde, y_tilde, rcond=None)[0]
print(np.round(beta_hat, 4))  # [ 0.9982 -2.006   0.5005]
```

## Python API

### High-level functions

| Function | Description |
|---|---|
| `solve(design, y, weights?, options?, preconditioner?, threads?)` | Solve a single right-hand side. Returns `SolveResult`. |
| `solve_batch(design, Y, weights?, options?, preconditioner?, threads?)` | Solve multiple RHS vectors together, which takes hard problems fewer iterations. `Y` has shape `(n_obs, k)`; pass it F-contiguous, as a C-order one with several columns is copied in full on every call. Returns `BatchSolveResult`. |

`design` is a 2-D `uint32` array of category codes with shape `(n_obs, n_factors)`, or a list of `Effect` terms for varying slopes. A `UserWarning` is emitted when a C-contiguous array is passed — if the data is already sorted by the largest factor, `np.asfortranarray(design)` gives faster solves; unsorted input is copied internally either way.

`threads` runs the call on a pool of that many threads, at most the available parallelism; the default is the global Rayon pool. The result is the same at any count.

### Persistent solver

For repeated solves with the same design matrix, `Solver` builds the preconditioner once and reuses it.

```python
from within import Solver

solver = Solver(fe)
r = solver.solve(y)                            # reuses preconditioner
r = solver.solve_batch(Y)

precond = solver.preconditioner                # picklable property
solver2 = Solver(fe, preconditioner=precond)   # skip re-factorization
```

| Property / Method | Description |
|---|---|
| `Solver(design, weights?, preconditioner?, threads?)` | Build solver and its preconditioner. The default builds the Schwarz factorization only when a solve escalates. |
| `.solve(y, options?, threads?)` | Solve a single RHS with the given LSMR tuning. Returns `SolveResult`. |
| `.solve_batch(Y, options?, threads?)` | Solve multiple RHS columns together. Returns `BatchSolveResult`. |
| `.preconditioner` | Return the built `Preconditioner` (picklable), or `None`. Reuse via `Solver(..., preconditioner=p)`. |


### Solver configuration

| Class | Description |
|---|---|
| `LsmrOptions(tol=1e-9, maxiter=1000, local_size=None)` | Modified LSMR. `local_size` enables windowed reorthogonalization. |

### Preconditioners

| Class | Description |
|---|---|
| `PreconditionerConfig.Off()` | Disable preconditioning. |
| `PreconditionerConfig.Additive()` | Additive Schwarz shortcut, built up front. |
| `PreconditionerConfig.Additive(local_solver?)` | Tuned additive Schwarz. Argument types import from `within.config`. |
| `PreconditionerConfig.Adaptive(local_solver?, stall?)` | Tuned form of the default; the factorization is built only on escalation. |
| `PreconditionerConfig.Diagonal()` | Diagonal/Jacobi preconditioner using `diag(S)^{-1}`, `S` the Gramian of the system with the largest term partialled out; a zero entry stays zero. |
| `Preconditioner` (built) | Reuse a previously-built preconditioner across solvers. Rebuild it if it was built while whole levels had zero weight and they have weight now: the solve can end with `converged=False`. |

Pass `None` (the default) for the adaptive ladder: diagonal, escalating to additive Schwarz on a stalled contraction.
`PreconditionerConfig` is a tagged union: each variant is a subclass, so instances
support `match`/`case` and compare by value. A built preconditioner exposes
the configuration whose ladder it belongs to as `.config`, preserved across pickling and reuse.

### Local solver configuration (advanced)

| Class | Description |
|---|---|
| `LocalSolverConfig(approx_chol?, schur?, dense_threshold?, scaling?)` | Schur complement reduction with approximate Cholesky on the reduced system. Default local solver. Import from `within.config`. Omit `schur` for the library default (approximate); pass `Schur.exact()` for the exact complement. |
| `Schur.approximate(config?)` / `Schur.exact()` | Schur-reduction mode for `LocalSolverConfig`. |
| `ApproxCholConfig(seed=0, split_merge=None)` | Approximate Cholesky parameters. |
| `ApproxSchurConfig(split=1)` | Approximate Schur complement sampling parameters; draws from `ApproxCholConfig.seed`. |

### Stopping and timing a call

Every call takes `control=`, a `Control`:

```python
control = within.Control(timeout=60)  # seconds; past them the call raises TimeoutError
result = within.solve(categories, y, control=control)
control.timings  # Timings(total=0.140, setup=0.013, ..., lsmr=0.081, fit=0.005, escalation=0.0)
control.timings.lsmr  # 0.081
```

`timings` is a dataclass, `Timings`, with the seconds each part took over all calls the control was passed to: `total`, `setup`, `design`, `diagonal`, `schwarz`, `solve`, `rhs`, `lsmr`, `fit` and `escalation`. A part that did not run took 0. A call that was stopped keeps what it took, and `timings` can be read from another thread while a call runs. Parts hold others (`setup` holds `schwarz`, `solve` holds `lsmr`), so they do not add up to `total`. A preconditioner's build is `diagonal` or `schwarz`.

With `history=True` it also keeps every iteration:

```python
control = within.Control(history=True)
result = within.solve_batch(categories, Y, control=control)
h = control.history
first = h.column == 0
plt.semilogy(h.iteration[first], h.backward_error[first])  # stops at tol
```

`history` is a dataclass, `History`, of equally long arrays, one entry per column and iteration: `solve`, `column`, `iteration`, `preconditioner`, `backward_error`, `normal_eq`, `residual` and `audited`. The errors are the solver's own estimates; where `audited`, `residual` was measured. `pandas.DataFrame(dataclasses.asdict(h))` makes a table of it. From Rust, `within::Recorder` keeps the same, and a listener of your own gets each iteration as `Note::Iteration`, whose `state.x()` is the iterate.

### Result types

**`SolveResult`**: `x` (coefficients), `demeaned` (residuals), `converged`, `iterations`, `residual`, `unidentified`, `layout`.

**`BatchSolveResult`**: Same fields, with `converged`, `iterations` and `residual` as lists (one entry per RHS).
