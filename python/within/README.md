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
from within import PreconditionerConfig, solve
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

Y = np.asfortranarray(np.column_stack([y, X]))  # F-contiguous: needs no copy
result = solve(fe, Y)
y_tilde, X_tilde = result.demeaned[:, 0], result.demeaned[:, 1:]
beta_hat = np.linalg.lstsq(X_tilde, y_tilde, rcond=None)[0]
print(np.round(beta_hat, 4))  # [ 0.9982 -2.006   0.5005]
```

## Python API

### High-level functions

| Function | Description |
|---|---|
| `solve(design, y, weights?, options?, preconditioner?, threads?, *, start?, control?)` | `y` has shape `(n_obs,)`, or `(n_obs, k)` for several responses, solved in groups of one to eight, which takes hard problems fewer iterations. A C-order matrix is copied on every call. Returns `SolveResult`. |

`design` is a 2-D `uint32` array of category codes with shape `(n_obs, n_factors)`, or a list of `Effect` terms for varying slopes. A `UserWarning` is emitted when a C-contiguous array is passed — if the data is already sorted by the largest factor, `np.asfortranarray(design)` gives faster solves; unsorted input is copied internally either way.

`threads` runs the call on that many threads, at most the available parallelism, which is the default unless `RAYON_NUM_THREADS` is set. Calls at the same time each have threads of their own. Without a `timeout`, the result is the same at any count.

`start` takes coefficients to start from, laid out as `SolveResult.x`, with a column for each of `y`'s. Those of a solve on the same design with other weights save iterations, as between the steps of a reweighted fit; a poor one can cost time or convergence, so where such a solve ends unconverged, other than at a `timeout`, solve again without it. The tolerance stays relative to `y`, but within it an early stop can leave more error than a solve from zero on ill-conditioned designs; tighten `tol` where that matters.

`control` takes a `Control(timeout=None, history=False)`: past `timeout` seconds a solve stops and returns what it has, each response still running with `stop` at `"interrupted"` and its last `x`, a valid `start`; a setup raises `TimeoutError`. `control.timings` sums the seconds its calls spent in `setup`, `preconditioner`, `solve` and `lsmr`. With `history=True`, `control.history` holds arrays with the `response`, `iteration`, `relative_residual` and `backward_error` of each iteration.

Ctrl-C stops a call from 32768 response values on. The `within` logger warns of responses that do not converge; at `INFO` it shows such a call's parts as they run, with bars on a terminal where `tqdm` is installed, and a smaller call's once it ends.

### Persistent solver

For repeated solves with the same design matrix, `Solver` builds the preconditioner once and reuses it.

```python
from within import Solver

solver = Solver(fe)
r = solver.solve(y)                            # reuses preconditioner
r = solver.solve(y, start=r.x)                 # starts from earlier coefficients
r = solver.solve(Y)                            # several responses, one per column

precond = solver.preconditioner                # picklable property
solver2 = Solver(fe, preconditioner=precond)   # skip re-factorization
```

| Property / Method | Description |
|---|---|
| `Solver(design, weights?, preconditioner?, threads?, *, control?)` | Build solver and its preconditioner. The default builds the Schwarz factorization only when a solve escalates. |
| `.solve(y, options?, threads?, *, start?, control?)` | Solve for one response or several, as `solve` does. Returns `SolveResult`. |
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
| `LocalSolverConfig(approx_chol?, schur?, dense_threshold?, scaling?, max_linked?)` | Schur complement reduction with approximate Cholesky on the reduced system. Default local solver. Import from `within.config`. Omit `schur` for the library default (approximate); pass `Schur.exact()` for the exact complement. `max_linked` (64) is how many unknowns of linked levels are solved together, after whole levels, an eighth as many; `0` turns it off. |
| `Schur.approximate(config?)` / `Schur.exact()` | Schur-reduction mode for `LocalSolverConfig`. |
| `ApproxCholConfig(seed=0, split_merge=2)` | Approximate Cholesky parameters. |
| `ApproxSchurConfig(split=1)` | Approximate Schur complement sampling parameters; draws from `ApproxCholConfig.seed`. |

### Result types

**`SolveResult`**: `x` (coefficients), `demeaned` (residuals), `stop` (why the solve ended), `backward_error` (measured, to compare with `tol`; NaN where another test decided), `converged`, `iterations`, `normal_eq_residual`, `unidentified`, `layout` (where each coefficient sits in `x`; `within.Design(fe).layout` is the same before a solve).

With a 2-D `y`, `x` and `demeaned` have a column for each response, and `stop`, `backward_error`, `converged`, `iterations` and `normal_eq_residual` are arrays with an entry for each. `np.all(result.converged)` checks a result for either `y`.
