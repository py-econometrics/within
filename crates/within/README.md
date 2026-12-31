# within

Solves linear fixed-effects models **y = D x + e** where D is a sparse
categorical design matrix. Modified LSMR with a domain-decomposition
(Schwarz) preconditioner backed by approximate Cholesky local solvers.
Designed for econometric panel data with millions of observations and
multiple high-dimensional fixed effects.

## Install

```
cargo add within
```

## Quick example

```rust
use ndarray::Array2;
use within::{solve, Control, LsmrOptions, PreconditionerConfig};

// Two factors: 100 levels each, 10 000 observations
let n_obs = 10_000usize;
let mut categories = Array2::<u32>::zeros((n_obs, 2));
for i in 0..n_obs {
    categories[[i, 0]] = (i % 100) as u32;
    categories[[i, 1]] = (i / 100) as u32;
}
let y: Vec<f64> = (0..n_obs).map(|i| i as f64 * 0.01).collect();

// Solve with library defaults: LSMR + the adaptive diagonal→Schwarz ladder
let result = solve(categories.view(), [&y], None, &LsmrOptions::default(), None, Control::default())
    .expect("solve should succeed");
assert!(result.solutions[0].converged());
println!("LSMR converged in {} iterations", result.solutions[0].iterations);

// Tighter tolerance, library-default preconditioner
let lsmr = LsmrOptions { tol: 1e-10, ..LsmrOptions::default() };
let precond = PreconditionerConfig::default();
let result = solve(categories.view(), [&y], None, &lsmr, &precond, Control::default())
    .expect("solve should succeed");
assert!(result.solutions[0].converged());

// Or opt into a diagonal/Jacobi preconditioner.
let diagonal = PreconditionerConfig::Diagonal;
let result = solve(categories.view(), [&y], None, &lsmr, &diagonal, Control::default())
    .expect("solve should succeed");
assert!(result.solutions[0].converged());
```

## Architecture

The crate is organized in four layers, each depending only on the ones above it:

1. **`design`** — The weight-free design `D = E • X`. `Design` lowers
   `Effect`s (`Design::new`) or an observation-major category matrix
   (`Design::from_categories`) into the shared incidence `E` (per-term level
   codes and coefficient layout) and each term's slope columns `X`.

2. **`system`** — The least-squares system for one weighting `W`.
   `ReducedDesign` is `D̃ = D·R`, each term's slopes orthogonalized within
   each level, with the term the rows are sorted by, `e`, eliminated;
   `SystemMatrix` is `A_r = (I − P_e) sqrt(W) D̃_k`, the system matrix LSMR
   iterates on. The preconditioners read `S = A_rᵀA_r` from it: `diag(S)`,
   its level blocks (`LevelBlocks`), and `D̃`'s channel blocks for `G`'s pair
   factors.

3. **`precond`** — `M ≈ S`: the diagonal and the additive Schwarz
   preconditioner, whose channel-pair subdomains (`build_subdomains`,
   the pair policy in `schwarz/pairs.rs`) wire approximate Cholesky local solvers into the generic `schwarz-precond`
   framework.

4. **`solver`** — `Solver` (a design and its preconditioner, reused across
   responses) and the one-shot entry point `solve`,
   with typed configuration (`LsmrOptions`, `PreconditionerConfig`).

## License

MIT

## References

- Correia, Sergio. "A feasible estimator for linear models with multi-way fixed effects." *Preprint* at http://scorreia.com/research/hdfe.pdf (2016).
- Gao, Y., Kyng, R. & Spielman, D. A. (2025). AC(k): Robust Solution of Laplacian Equations by Randomized Approximate Cholesky Factorization. *SIAM Journal on Scientific Computing*.
- Toselli & Widlund (2005). *Domain Decomposition Methods — Algorithms and Theory*. Springer.
- Xu, J. (1992). Iterative Methods by Space Decomposition and Subspace Correction. *SIAM Review*, 34(4), 581--613.
