# How `within` works

**Overview** · [1 The problem](how-it-works/1_problem.md) · [2 Eliminating the largest term](how-it-works/2_elimination.md) · [3 Preconditioning](how-it-works/3_preconditioning.md) · [4 Local solves](how-it-works/4_local_solves.md) · [5 Stopping](how-it-works/5_stopping.md) · [6 Slopes](how-it-works/6_slopes.md) · [7 The coarse space](how-it-works/7_coarse_space.md) · [Proofs](appendix_proofs.md)

`within` removes fixed effects from a response: given $y$ and a design $D$ of categorical terms
(worker, firm, year, …), it computes the **demeaned response** $\tilde y = y - D\hat\beta$, what is
left of $y$ after the best fit by the fixed effects, and the coefficients $\hat\beta$. By the
Frisch–Waugh–Lovell theorem, a regression with many fixed effects needs exactly this for $y$ and
for every column of $X$, so it is the step that dominates the cost.

These pages explain how `within` computes it, for anyone who wants to understand the algorithm.
One small worker–firm–year panel runs through every chapter, so each idea can be checked by hand.

---

## The pipeline

![The within pipeline](images/pipeline.svg)

Source: [`pipeline.dot`](images/src/pipeline.dot), rendered with Graphviz (`dot -Tsvg`).

## Three ideas

Each is built up from scratch in the chapters (1 for factor width, 2 for Laplacians, 3 for
LSMR and Schwarz, 5 for the stop); here they are in one line each.

1. **Solve exactly what is cheap.** A term's own block of the normal equations is diagonal (with
   slopes, after orthogonalizing each level), because no observation has two levels of the same
   term. Anything confined to one term is a pass over its rows. `within` uses this twice: to
   orthogonalize slopes, and to eliminate the largest term from the problem before iterating.
2. **Precondition on pieces of factor width 2.** What remains couples the terms. Restricted to a
   pair of terms, each observation touches exactly two coefficients, so the pair's block is a graph
   Laplacian in disguise, and Laplacians have nearly-linear-time approximate solvers. Additive
   Schwarz combines one such solve per pair into a preconditioner for LSMR.
3. **Certify the stop.** LSMR's cheap progress estimates live in the preconditioner's geometry.
   `within` lets them only ask for a stop; a measurement of the actual residual and gradient grants
   it, so `converged` means the answer is the exact solution of a problem within the tolerance.

## The chapters

| Chapter | Answers |
|---|---|
| [1 The problem](how-it-works/1_problem.md) | What is solved, what "solved" means, and why the classical algorithm (MAP) is slow on low-mobility panels |
| [2 Eliminating the largest term](how-it-works/2_elimination.md) | How one term is removed exactly, and what the remaining system means |
| [3 Preconditioning](how-it-works/3_preconditioning.md) | What LSMR needs, the diagonal-then-Schwarz ladder, and why subdomains are pairs of terms |
| [4 Local solves](how-it-works/4_local_solves.md) | How each pair's block is solved: Laplacian, elimination, approximate Cholesky |
| [5 Stopping](how-it-works/5_stopping.md) | When an answer is good enough, and how `within` knows |
| [6 What changes with varying slopes](how-it-works/6_slopes.md) | Orthogonalization, the level blocks of $S$ after elimination and Schwarz's level subdomains, signed pair blocks, scaling, frustration |
| [7 The coarse space](how-it-works/7_coarse_space.md) | A small exact solve on top of the one-level map: which directions are slow, and how their columns are found (design, not yet in the library; the top of `Adaptive`'s climb, on Schwarz) |
| [Proofs](appendix_proofs.md) | Every proposition the chapters state and do not cite from the literature, proved once, with the code that relies on it |
| [State model](reference/state_model.md) | A compact reference: every matrix class the pipeline passes through, and every transformation between them |

**Reading paths.** To understand what `within` does and when it struggles, read 1, 2 and 3,
skim 4, and in 5 read 5.5 and 5.6, where the signs of trouble are (`converged = false`, false
convergence); read 6 if you use slopes, with 6.6 on unscalable components. To work on the numerics, read everything, with the
proofs alongside. The [glossary](../GLOSSARY.md) defines every term and symbol the chapters use.

## Where the code lives

| Crate | Holds |
|---|---|
| `crates/within` | The design, orthogonalization, the reduced system, the ladder and the Schwarz rung |
| `crates/schwarz-precond` | Modified LSMR with its audits, and the generic additive Schwarz preconditioner |
| `crates/within-py` | The Python bindings (`within-py` on PyPI) |
| [approx-chol](https://github.com/aai-institute/approx-chol) | The local solver: approximate Cholesky for factor-width-2 blocks (a dependency, pinned at 0.8.2) |
