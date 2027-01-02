# within

`within` provides high-performance solvers for projecting out high-dimensional fixed effects from regression problems.

By the Frisch-Waugh-Lovell theorem, estimating a regression of the form *y = Xβ + Dα + ε* reduces to a sequence of least-squares projections, one for y and one for each column of X, followed by a cheap regression fit on the resulting residuals. The projection step of solving the normal equations *D'Dx = D'z* is the computational bottleneck, which is the problem `within` is designed to solve.

`within`'s solvers are tailored to the structure of fixed effects problems, which can be represented as a graph (as first noted by Correia, 2016). Concretely, `within` uses modified LSMR with a domain decomposition (Schwarz) preconditioner, backed by approximate Cholesky local solvers (Gao et al, 2025).

## Scope

`within` is a low-level fixed-effects kernel. Callers pass categorical labels as `uint32` F-order (column-major) arrays. Labels need not be contiguous: observed labels are compacted internally, while result layouts retain the caller-visible labels. Formula-level convenience — DataFrames, string/object categoricals, `pandas.factorize`, and formula parsing — is intentionally out of scope and belongs to a frontend layer built on top. The pyfixest-style workflow is served by such a frontend calling `within` underneath.

## Installation

You can install Python bindings from PyPi by running 

```bash
pip install within_py
```

Wheels ship for CPython 3.10+ (one `abi3` wheel per platform), free-threaded CPython 3.14+ (`cp314t`; PyO3 dropped experimental 3.13t support), and PyPy 3.11 (PyO3's minimum supported PyPy version; earlier PyPy releases are rejected at build time). CPython 3.15's `abi3t` (PEP 803, [PyO3/maturin#3064](https://github.com/PyO3/maturin/issues/3064)) will let the free-threaded build fold back into a single wheel per platform.

musllinux ships no PyPy wheel at all — the `musllinux_1_2` build image bundles no PyPy interpreter.

## Python Quickstart

`within`'s main user-facing function is `solve`. Provide a 2-D `uint32` array of category codes (one column per fixed-effect factor) and a response vector `y`. The solver finds x in the normal equations **D'D x = D'y**, where D is the sparse categorical design matrix.

```python
import numpy as np
from within import solve, LsmrOptions, PreconditionerConfig

np.random.seed(1)
n = 100_000
fe = np.asfortranarray(np.column_stack([
    np.random.randint(0, 500, n).astype(np.uint32),
    np.random.randint(0, 200, n).astype(np.uint32),
]))
y = np.random.randn(n)

# Default: the adaptive diagonal→Schwarz ladder + LSMR
result = solve(fe, y)

# Custom tolerance / iteration cap
result = solve(fe, y, options=LsmrOptions(tol=1e-10, maxiter=2000))

# Weighted solve
result = solve(fe, y, weights=np.ones(n))

# Opt into diagonal/Jacobi preconditioning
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

### Varying slopes

Pass a list of `Effect` terms instead of a categories array. Each term is a
factor's level codes, an intercept unless `intercept=False`, and zero or more slope
covariates (per-level slopes, as in fixest's `f[z]` notation).

```python
from within import solve, Effect

firm = np.random.randint(0, 500, n).astype(np.uint32)
year = np.random.randint(0, 20, n).astype(np.uint32)
x = np.random.randn(n)  # covariate whose slope varies by firm

result = solve(
    [
        Effect(firm, intercept=True, slopes=[x]),  # firm intercept + firm-specific x slope
        Effect(year, intercept=True),              # year intercept
    ],
    y,
)

# Read firm level 3's x-slope via the layout map (column 0 = intercept, 1 = first slope):
i = result.layout.index(0, 3, 1)
print(result.x[i])

# Or every firm's x-slope, with the firms they belong to:
firms, x_slopes = result.layout.labels(0), result.x[result.layout.slots(0, 1)]
```

Rescale extreme slopes: the solver squares their deviations from the level mean (without an
intercept, their values). Around 1e154 and above that raises `ValueError`; around 1e-162 and below, a
slope can be dropped as if constant. On rows with zero weight, mark a missing slope value with 0, not
with the largest float.

## Python API

### High-level functions

| Function | Description |
|---|---|
| `solve(design, y, weights?, options?, preconditioner?, threads?, *, start?, control?)` | `y` has shape `(n_obs,)`, or `(n_obs, k)` for several responses, solved in groups of one to eight, which takes hard problems fewer iterations. A C-order matrix is copied on every call. Returns `SolveResult`. |

`design` is a persistent `Design`, a 2-D `uint32` array of shape `(n_obs, n_factors)`, or a list of `Effect` terms (see [Varying slopes](#varying-slopes)). A `UserWarning` is emitted when a C-contiguous categories array is passed — use `np.asfortranarray(design)` for best performance.

`threads` runs the call on that many threads, at most the available parallelism, which is the default unless `RAYON_NUM_THREADS` is set. Calls at the same time each have threads of their own. Without a `timeout`, the result is the same at any count.

`start` takes coefficients to start from, laid out as `SolveResult.x`, with a column for each of `y`'s. Those of a solve on the same design with other weights save iterations, as between the steps of a reweighted fit; a poor one can cost time or convergence, so where such a solve ends unconverged, other than at a `timeout`, solve again without it. The tolerance stays relative to `y`, but within it an early stop can leave more error than a solve from zero on ill-conditioned designs; tighten `tol` where that matters.

`control` takes a `Control(timeout=None, history=False)`: past `timeout` seconds a solve stops and returns what it has, each response still running with `stop` at `"interrupted"` and its last `x`, a valid `start`; a setup raises `TimeoutError`. `control.timings` sums the seconds its calls spent in `setup`, `preconditioner`, `solve` and `lsmr`. With `history=True`, `control.history` holds arrays with the `response`, `iteration`, `relative_residual` and `backward_error` of each iteration.

Ctrl-C stops a call from 32768 response values on. The `within` logger warns of responses that do not converge; at `INFO` it shows such a call's parts as they run, with bars on a terminal where `tqdm` is installed, and a smaller call's once it ends.

### Persistent solver

For repeated solves with the same design matrix, `Design` reuses the preprocessed observation storage and `Solver` builds the weight-dependent state and preconditioner once.

```python
from within import Design, Solver, solve

design = Design(fe)
solver = Solver(design)
r = solver.solve(y)                            # reuses preconditioner
r = solver.solve(y, start=r.x)                 # starts from earlier coefficients
r = solver.solve(Y)                            # several responses, one per column

precond = solver.preconditioner                # picklable property
solver2 = Solver(design, preconditioner=precond)  # skip re-factorization

# Reuse design preprocessing while rebuilding weight-dependent solver state.
weighted = solve(design, y, weights=np.ones(n))
```

| Property / Method | Description |
|---|---|
| `Design(design, threads?)` | Build an owned native design for reuse across solves and solvers. Its `layout` says where each coefficient goes in `x` and `start`, before any solve. |
| `Solver(design, weights?, preconditioner?, threads?, *, control?)` | Build solver and its preconditioner. The default builds the Schwarz factorization only when a solve escalates. |
| `.solve(y, options?, threads?, *, start?, control?)` | Solve for one response or several, as `solve` does. Returns `SolveResult`. |
| `.preconditioner` | Return the built `Preconditioner` (picklable), or `None`. Reuse via `Solver(design, preconditioner=p)`. |


### Solver configuration

| Class | Description |
|---|---|
| `LsmrOptions(tol=1e-9, maxiter=1000, local_size=None)` | Modified LSMR. `local_size` enables windowed reorthogonalization. |

### Preconditioners

The `preconditioner` argument accepts any of:

| Form | Meaning |
|---|---|
| `None` (default) | Library default — Adaptive: diagonal, escalating to additive Schwarz on a stalled contraction. |
| `PreconditionerConfig.Off()` | Explicit identity — solve unpreconditioned. |
| `PreconditionerConfig.Additive()` | Additive Schwarz shortcut, built up front. |
| `PreconditionerConfig.Diagonal()` | Diagonal/Jacobi preconditioner using `diag(S)^{-1}`, `S` the Gramian of the system with the largest term partialled out; a zero entry stays zero. |
| `PreconditionerConfig.Additive(local_solver?)` | Tuned additive Schwarz. Argument types import from `within.config`. |
| `PreconditionerConfig.Adaptive(local_solver?, stall?)` | Tuned form of the default; the factorization is built only on escalation. |
| `Preconditioner` instance | Reuse a previously-built preconditioner across solvers. Rebuild it if it was built while whole levels had zero weight and they have weight now: the solve can end with `converged=False`. |

`PreconditionerConfig` is a tagged union: each variant is a subclass, so instances
support `match`/`case` and compare by value. A built preconditioner exposes
the configuration used to construct it as `.config`, preserved across pickling and reuse.

### Local solver configuration (advanced — `within.config`)

| Class | Description |
|---|---|
| `LocalSolverConfig(approx_chol?, schur?, dense_threshold=24, scaling?, max_linked=64)` | Schur reduction + approximate Cholesky. Omit `schur` for the library-default approximate variant; pass `schur=Schur.exact()` to request an exact Schur (slower, used for validation). `max_linked` is how many unknowns of linked levels are solved together, after whole levels, an eighth as many; with several slopes per effect 128 can be faster, and `0` turns it off. |
| `Schur.approximate(config?)` / `Schur.exact()` | Schur-reduction mode passed as `LocalSolverConfig(schur=...)`. |
| `ApproxCholConfig(seed=0, split_merge=2)` | Approximate Cholesky parameters. |
| `ApproxSchurConfig(split=1)` | Approximate Schur complement sampling parameters; draws from `ApproxCholConfig.seed`. |

### Result types

**`SolveResult`**: `x` (coefficients), `unidentified` (directions the data cannot identify, as `UnidentifiedDirection(term, level, column)` records), `layout` (a `CoefficientLayout` mapping a `(term, level, column)` address to its index along `x`'s first axis and back; `slots(term, column)` is a whole column's slice, one entry for each of `labels(term)`, ascending), `demeaned` (residuals), `stop` (why the solve ended), `backward_error` (measured, to compare with `tol`; NaN where another test decided), `converged`, `iterations`, `normal_eq_residual`.

With a 2-D `y`, `x` and `demeaned` have a column for each response, and `stop`, `backward_error`, `converged`, `iterations` and `normal_eq_residual` are arrays with an entry for each. `np.all(result.converged)` checks a result for either `y`.

Coefficients for unidentified directions are pinned to the **minimal-norm** value `0` (never NaN). `unidentified` lists only directions within one level.

The data also leave shifts between terms open: adding a constant to every worker's coefficient and subtracting it from every firm's changes no fitted value. Which of these equally good `x` you get can depend on the preconditioner and change between versions, and differs from tools that drop a reference level. `demeaned` is unaffected. To compare coefficients, normalize them first.

Accuracy is relative to the largest response: in a weighted solve, a placeholder such as `1e15` left in `y` can shift other levels' `demeaned` by about `1e-3`, still with `converged=True`. Remove such values first.

If `converged` is `False`, `stop` says why: `"iteration_limit"` where `maxiter` came first, `"floor"` where LSMR's estimate met `tol` but the measured error did not, `"start_refuted"` where a solve from `start` met `tol` with a wrong result, `"interrupted"` where the `timeout` came first. Except at a `"start_refuted"`, `backward_error` says how far the solve is from `tol`. At an `"iteration_limit"` or a `"floor"`, check first whether `tol` was attainable: below about `1e-16 * norm(t) / norm(demeaned)`, with `t` the largest term's fitted values (with weights, scale both by `sqrt(weights)`), rounding hides any further progress. Terms several times the size of `y` that cancel get there first. Raise `tol` above that value, as more iterations do not help there. With an attainable `tol`, raise `maxiter` at an `"iteration_limit"`. Effects below about `1e-15` of `y` count as its rounding: they are not solved for and stay in `demeaned`.

## Rust API

```rust
use ndarray::Array2;
use within::{solve, Control, LsmrOptions, PreconditionerConfig, Schwarz};
use within::config::LocalSolverConfig;

let categories = /* Array2<u32> of shape (n_obs, n_factors) */;
let y: &[f64] = /* response vector */;

// Default: LSMR + the adaptive ladder (None → library default)
let r = solve(&categories, [&y], None, None, None, Control::default())?;
assert!(r.converged());

// Tighter tolerance with Schwarz built up front
let lsmr = LsmrOptions { tol: 1e-10, ..LsmrOptions::default() };
let precond = PreconditionerConfig::Schwarz(Schwarz {
    local_solver: LocalSolverConfig::default(),
});
let r = solve(&categories, [&y], None, &lsmr, &precond, Control::default())?;

// Opt into diagonal/Jacobi preconditioning
let diagonal = PreconditionerConfig::Diagonal;
let r = solve(&categories, [&y], None, &lsmr, &diagonal, Control::default())?;
```

Persistent solver — build once, solve many:

```rust
use ndarray::array;
use within::{solve, Channel, CoefficientAddress, Control, Design, Solver};

// Caller labels are deliberately non-contiguous.
let categories = array![
    [10_u32, 100],
    [20, 100],
    [10, 900],
    [20, 900],
];
let y = [1.0, 2.0, 3.0, 4.0];

// Build and compact the design once, then share it across solvers.
let design = Design::from_categories(categories.view())?;
let unweighted = Solver::new(&design, None, None, Control::default())?;
let weights = [1.0, 2.0, 1.0, 2.0];
let weighted = Solver::new(&design, Some(&weights), None, Control::default())?;

let result = unweighted.solve([&y], None, Control::default())?;
let weighted_result = weighted.solve([&y], None, Control::default())?;
let one_shot_result = solve(&design, [&y], None, None, None, Control::default())?;
assert!(weighted_result.converged() && one_shot_result.converged());

// Coefficients are addressed by the caller's labels.
let address = CoefficientAddress {
    channel: Channel { term: 1, column: 0 },
    level: 900,
};
let slot = result.layout.index(address).expect("observed label");
assert_eq!(result.layout.address(slot), Some(address));
assert_eq!(result.solutions[0].x.len(), 4); // two observed levels in each of two factors
```

`solve` and `Solver::new` take the preconditioner as `impl Into<PreconditionerInput>`:
`None` (library default), a `&PreconditionerConfig` or owned `PreconditionerConfig`
(e.g. `PreconditionerConfig::Off` for the identity), or an owned/borrowed
`Preconditioner` for reuse. LSMR options are `impl Into<Option<&LsmrOptions>>`, so
`None` accepts the defaults and `&opts` overrides them. Several responses are solved together,
`solver.solve([&y, &x], None, Control::default())?`, with a `Solution` for each in `solutions`;
`SolveResult::converged()` checks them all.
`ResponseInput::new(&y).with_start(&x)` in place of `&y` starts from the coefficients `x` of an
earlier solve on the same design.

The `Control` comes last: it can stop the call, say at a `Deadline`, and a listener such as
`Timings` or `History` hears its `Step`s. `Control::default()` does neither. A stopped solve returns
each response still running at its last `x`, with `Stop::Interrupted`.

| Type | Variants / Fields |
|---|---|
| `Design` | Reusable immutable design; build with `Design::from_categories` or `Design::new`, then share via `Solver::new(&design, ...)` or `solve(&design, ...)`. |
| `LsmrOptions` | `{ tol: f64, maxiter: usize, local_size: Option<usize> }` |
| `PreconditionerConfig` | `Off` \| `Schwarz(Schwarz)` \| `Diagonal` \| `Adaptive { stall: Staleness, schwarz: Schwarz }` (`#[non_exhaustive]`) |
| `Schwarz` | `{ local_solver: LocalSolverConfig }` |
| `LocalSolverConfig` | `{ approx_chol, schur: SchurMode, dense_threshold, scaling, max_linked }` |
| `SchurMode` | `Approximate(ApproxSchurConfig)` \| `Exact` |
| `ResponseInput` | `ResponseInput::new(y)`, `.with_start(x)`; `&y` converts into one that starts at zero |
| `Preconditioner` | Opaque built handle — reuse via `Solver::new(.., precond, control)` (owned or `&`) |
| `Effect` | `Effect::new(levels: &[u32], intercept: bool, slopes: impl IntoIterator<Item = &[f64]>) -> Result<Self, BuildError>` |
| `CoefficientAddress` | `{ channel: Channel { term, column }, level: u32 }` |
| `CoefficientLayout` | From `Design::layout` or `SolveResult::layout`: `index(CoefficientAddress) -> Option<usize>`, `address(usize) -> Option<CoefficientAddress>`, `slots(Channel) -> Option<Range<usize>>`, `labels(term)` (ascending), `n_dofs()`, `n_terms()`, `n_levels(term)`, `n_columns(term)` |

### Varying slopes

Pass a list of `Effect`s, an array or a `Vec`, instead of a categories matrix. Each term is a factor's
level codes plus an optional intercept and zero or more slope covariates
(per-level slopes, as in fixest's `f[z]` notation).

```rust
use within::{solve, Channel, CoefficientAddress, Control, Effect};

let firm: &[u32] = /* level codes */;
let year: &[u32] = /* level codes */;
let x: &[f64] = /* covariate whose slope varies by firm */;

let terms = [
    Effect::new(firm, true, [x])?,  // firm intercept + firm-specific x slope
    Effect::new(year, true, [])?,   // year intercept
];
let r = solve(terms, [&y], None, None, None, Control::default())?;

// Read firm level 3's x-slope via the layout map (column 0 = intercept, 1 = first slope):
let at = CoefficientAddress { channel: Channel { term: 0, column: 1 }, level: 3 };
println!("{}", r.solutions[0].x[r.layout.index(at).unwrap()]);
```

`Solver::new` takes the same effects, so a slope design can be reused
across solves like any other.

### Lower-level access

| Module | Visibility | Key types |
|---|---|---|
| `within::config` | public | `LsmrOptions`, `PreconditionerConfig`, `LocalSolverConfig`, `SchurMode`, `ApproxCholConfig`, `ApproxSchurConfig`, `ScalingConfig` |
| `within::error` | public | `WithinError`, `BuildError`, `SolveError` |
| `design` / `system` / `precond` / `solver` / `linalg` | `pub(crate)` | implementation layers — public items are re-exported at the crate root |

## Project structure

```
crates/
  schwarz-precond/   Generic domain decomposition library (traits, solvers, Schwarz preconditioners)
  within/            Core fixed-effects solver (design, system, precond, solver)
  within-py/         PyO3 bridge (cdylib → within._within)
python/within/       Python package re-exporting the Rust extension
benchmarks/          Python benchmark framework
```

## Development

Uses [pixi](https://pixi.sh) as the task runner.

```bash
pixi run develop                         # Build Rust extension (release mode)
pixi run test                            # Rebuild + pytest
cargo test --workspace                   # Rust tests only
cargo bench -p within                    # Criterion benchmarks
pixi run python -m benchmarks run all    # Python benchmarks
```

Rust changes require rebuilding before running Python code (`pixi run develop`).

## License

MIT

## References

- Correia, Sergio. "A feasible estimator for linear models with multi-way fixed effects." *Preprint* at http://scorreia.com/research/hdfe.pdf (2016).
- Gao, Y., Kyng, R. & Spielman, D. A. (2025). AC(k): Robust Solution of Laplacian Equations by Randomized Approximate Cholesky Factorization. *SIAM Journal on Scientific Computing*.
- Toselli & Widlund (2005). *Domain Decomposition Methods — Algorithms and Theory*. Springer.
- Xu, J. (1992). Iterative Methods by Space Decomposition and Subspace Correction. *SIAM Review*, 34(4), 581--613.
