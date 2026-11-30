# How `within` works

**Overview** · [1 The problem](how-it-works/1_problem.md) · [2 Eliminating the largest term](how-it-works/2_elimination.md) · [3 Preconditioning](how-it-works/3_preconditioning.md) · [4 Local solves](how-it-works/4_local_solves.md) · [5 Stopping](how-it-works/5_stopping.md) · [6 Slopes](how-it-works/6_slopes.md) · [Proofs](appendix_proofs.md)

`within` removes fixed effects from a response: given $y$ and a design $D$ of categorical terms
(worker, firm, year, …), it computes the **demeaned response** $\tilde y = y - D\hat\beta$, what is
left of $y$ after the best fit by the fixed effects, and the coefficients $\hat\beta$. By the
Frisch–Waugh–Lovell theorem, a regression with many fixed effects needs exactly this for $y$ and
for every column of $X$, so it is the step that dominates the cost.

These pages explain how `within` computes it, for anyone who wants to understand the algorithm.
One small worker–firm–year panel runs through every chapter, so each idea can be checked by hand.

---

## The pipeline

```mermaid
flowchart TD
    IN["y, design D, weights W"]
    ORTH["Orthogonalize each term with slopes, level by level<br/>(chapter 6)"]
    ELIM["Eliminate the largest term e exactly:<br/>demean by e, segment by segment<br/>(chapter 2)"]
    SYS["Reduced system: min ‖b − A_r x‖ on the other terms"]
    LSMR["Modified LSMR on A_r<br/>(chapter 3)"]
    DIAG["Diagonal preconditioner<br/>diag(S)"]
    SCHW["Additive Schwarz over channel pairs:<br/>one Laplacian per pair, approximate Cholesky<br/>(chapters 3, 4)"]
    AUDIT["Audit: measure r and A_rᵀr;<br/>certify, calibrate, or restart<br/>(chapter 5)"]
    OUT["Recover e's coefficients, map back to the caller's basis:<br/>β̂ and ỹ"]

    IN --> ORTH --> ELIM --> SYS --> LSMR
    LSMR -- "starts on" --> DIAG
    DIAG -- "on a stall" --> SCHW
    DIAG -. "M⁻¹ once per iteration" .-> LSMR
    SCHW -. "M⁻¹ once per iteration" .-> LSMR
    LSMR -- "estimate meets its trigger" --> AUDIT
    AUDIT -- "refuted: continue" --> LSMR
    AUDIT -- "certified" --> OUT
```

## Three ideas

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
| [6 What changes with varying slopes](how-it-works/6_slopes.md) | Orthogonalization, signed pair blocks, scaling, frustration |
| [Proofs](appendix_proofs.md) | Every proposition the chapters state, proved once, with the code that relies on it |
| [State model](reference/state_model.md) | A compact reference: every matrix class the pipeline passes through, and every transformation between them |

**Reading paths.** To understand what `within` does and when it struggles, read 1, 2 and 3,
skim 4 and 5, and read 6 if you use slopes. To work on the numerics, read everything, with the
proofs alongside. The [glossary](../GLOSSARY.md) defines every term and symbol the chapters use.

## Where the code lives

| Crate | Holds |
|---|---|
| `crates/within` | The design, orthogonalization, the reduced system, the ladder and the Schwarz rung |
| `crates/schwarz-precond` | Modified LSMR with its audits, and the generic additive Schwarz preconditioner |
| `crates/within-py` | The Python bindings (`within_py` on PyPI) |
| [approx-chol](https://github.com/aai-institute/approx-chol) | The local solver: approximate Cholesky for factor-width-2 blocks (a dependency, pinned at 0.8.2) |
