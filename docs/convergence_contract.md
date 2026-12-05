# The convergence contract

What a preconditioner for within's reduced system must deliver as the panel grows, stated so
that measurements decide it. It replaces the unstated contract "iteration count flat in n".

Dated 2026-12-02, on `feat/structural-deflation` (a82fbfd5). The measurements behind it are listed in
§8. Two things changed after that date. #661 removed fixed `Coarse` from main before any release,
so §7's "closest within within" describes a variant no longer in within. #665 gave Schwarz the
level subdomains (how-it-works 6.4), and the patch space is to be ported on that Schwarz as the
top of `Adaptive`'s climb, not on level blocks (§7, "What to build"). The numbers marked *campaign* were taken for this document: main's extension (the
`akm_slopes` panels, seed 42, tol 1e-8, 4 threads, release build).

## 1. The contract in one page

Every term below is computed from what a run records (§4). A variant **meets** the contract on a
panel when every run meets C1 and the size ladder meets C2 and C3.

- **C1 Termination.** Every run ends in a certified stop (chapter 5, §5.3) within its iteration
  budget. If a run ends any other way:
  - *False convergence*: the run reports converged and the exit audit refutes it. Breaks.
  - *Stall*: the run ends uncertified, and its best certified backward error gained less than one
    decade over the second half of the run. Breaks.
  - *Censored*: the run ends uncertified and was still progressing. It breaks if the Jacobi
    reference (fixed `Diagonal`) certifies the same input within the same budget. If the reference
    does not, both runs are repeated with a larger budget.
  - A run that ends uncertified and records neither its history nor a reference cannot be shown
    to meet C1, so it breaks.
- **C2 Controlled growth.** On a size ladder (at least 3 sizes, `n_L/n_1 ≥ 16`, same generator,
  tol and threads), with `P(n) = (ln n)^{3/2}` and `τ = 0.04`:
  - class **E** (the problem is not hard, §3): `k(n) ≤ k(n_1) · P(n)/P(n_1) · (1+τ)`;
  - classes **H** and **O** (hard, or open): `k(n) ≤ max(k(n_1) · P(n)/P(n_1), k_J(n)) · (1+τ)`,
    where `k_J(n)` is the Jacobi reference's iteration count on the same input.

  On an ε-ladder (fixed `n`, the near-collinearity ε shrinking from `ε_1`), the same rule
  applies with `P` constant: `k(ε) ≤ max(k(ε_1), k_J(ε)) · (1+τ)`.
- **C3 No explosion.** Each of the following must grow per observation no faster than
  `P(n)/P(n_1) · (1+τ)` from its value at `n_1`: setup peak bytes, the values stored in every
  factor and coarse block, and the coarse dimension (columns of `Z`, or of the deflation's `W`).
  Setup time obeys the same bound, with `τ` replaced by its measured spread across rounds. A build
  must also stay inside every budget the code declares (today: the coarse factor's
  `L ≤ n_obs` values), or decline before it allocates past that budget.

**Attribution.** A C1 or C3 break is a failure of the method on every class. A C2 break is also
the method's failure: on class E, nothing about the problem forbids polylogarithmic growth; on
classes H and O, the allowance already contains the price of the problem, measured as the
growth of the Jacobi reference. Growth above polylog, but within the Jacobi branch, is the price
of the problem. It is acceptable only on H and O.

Stall is defined here as the residual not progressing. Within's issues used the word for
`Staleness` firing (chapter 3, §3.2: four contractions above 0.7). That rule is a trigger to
climb the ladder, and it fires on runs that converge in 50 iterations. This document calls those
events climbs.

## 2. Why "flat in n" is the wrong contract

Kyng & Zhang (2017, arXiv:1705.02944, Zotero `UWC9INMI`, Thm. 1.1/3.2) prove the following.
Suppose a solver handles 2-commodity Laplacians, general 2D truss stiffness matrices or isotropic
2-TV matrices in `Õ(s^a)` time, with only logarithmic dependence on condition number κ and
accuracy. Then it solves every linear system with polynomially bounded integer entries and
condition number in `Õ(s^a)`. The strict integer class `MC₂^{>,ℤ}` already suffices. The
barrier is the log-κ regime. A cost polynomial in κ is not ruled out, and the result is
worst-case.

"Flat in n at linear setup", demanded on every input of a class, is the log-κ promise. Here is
why. Take any growing family of instances. A method with `k(n) ≤ k(n_1)` and `O(n)` setup costs
`O(n)` per solve, uniformly in κ, because `k(n_1)` is bounded by the first instance's dimension.
§3 shows that within's slope designs contain the hard class. On those designs a flat contract
therefore promises a near-linear solver for all linear systems.

The measurements cannot prove a worst-case barrier, because the generated panels are not worst
cases. Some variants do hold iterations flat at linear setup on them: `Coarse` on mobility 0.05
and the patch spike on the mobility cells (§6.1). But the trade the barrier predicts shows
up wherever a variant forced flatness onto a cell its structure did not fit. These variants paid
in a setup quantity that grows faster than `n`:

- Unsmoothed aggregates (#612 Q2), sorted near-shared cell: iterations held at 87 / 97 / 97 from
  250k to 4M rows. The end peak grew +16 / +27 / +96% over base. At 10M the build declines
  `OverBudget` after 14.8 s at 18.1 GB, against base's 7.2 GB.
- Raw basis + pairs + aggregates (#614 Q3): 70 / 84 / 86 iterations; end peak 205 / 922 / 5,986 MB
  (1.82× per observation over 16×).
- Patch spike, older configuration, mobility 0.05 near-shared: 54 / 71 / 57 / 45 iterations from
  3M to 100M rows. Its coarse factor held 12–15 values per column up to 30M and 50.8 at 100M. Per
  observation, the factor went from 0.035 to 0.197 values between 30M and 100M, 5.6× in one
  step (§6.3).

## 3. Which of within's model classes are hard

Notation: each observation `e` joins one level of each factor. A factor with an intercept and
one slope on covariate `z` contributes `u_eᵀθ` with `u_e = (1, z_e)`.

### 3.1 The sketch holds, in a stronger form

**Claim 1. Two factors, a slope on one side only, observation weights: contains every
2-commodity Laplacian.** The other factor may have an intercept only.

Kyng–Zhang Def. 1.2: a 2-commodity incidence row is `√w · sᵀ(x_i − x_j)` with
`s ∈ {(1,0), (0,1), (1,±1)}`. The sign of the third type does not matter: `diag(1,−1)` applied
to every vertex swaps `(1,1)` and `(1,−1)` and fixes the other two.

1. *Change of basis.* Any three distinct covariate values give three pairwise non-parallel
   vectors `u = (1, z)`, and a 2×2 map sends three such vectors to multiples of any three such
   targets. (Projective maps of the line are 3-transitive.) Take z ∈ {0, 2, 1} and `T = U⁻¹`, where
   `U` has rows `(1,0)` and `(1,2)`. Then `u_zᵀT = (1,0)`, `(0,1)` and `½(1,1)`. Put `θ_i = T x_i`
   for every worker.
2. *One firm per edge.* For a 2-commodity edge `(i, j, s, w, d)`, add a firm with two
   observations: worker `i` and worker `j`, both at the `z` of direction `s`. Both carry weight
   `2w·c_s²`, with `c_s ∈ {1, 1, 2}` the scale from step 1, and responses `d/c_s` and `0`. Then
   eliminate the firm's intercept: `min_φ W(a+φ)² + W(b+φ)² = (W/2)(a−b)²`. The firm contributes
   exactly `w(sᵀ(x_i − x_j) − d)²`.

The Schur complement of within's system onto the workers is therefore the 2-commodity Laplacian,
right-hand side included. Checked numerically on random instances (18 edges, 7 vertices, all three
directions): matrix and right-hand side agree to 1.8e-16 and 3.2e-16 relative
(`prototypes/convergence-contract/kz_embed.py`).

**Claim 2. Two-sided slopes on a shared covariate (the sketch): also hard.** This was verified
two ways:

- *Through Claim 1.* A firm whose observations all share one `z` value has an unidentified slope,
  and within drops it (appendix A.9). The instance is then Claim 1's.
- *As sketched.* Flip φ's sign to get the incidence block with `S = T = u_eᵀ`. Then make the graph
  bipartite by subdividing each edge with a midpoint firm `k`. Rows `√(2w)[sᵀ(x_i − x_k) − d/2]`
  and `√(2w)[sᵀ(x_k − x_j) − d/2]` have their minimum over `x_k` at `x_k = (x_i + x_j)/2`, for every
  direction at once, with value `w(sᵀ(x_i − x_j) − d)²`. Checked numerically to 3.3e-16.

**What the reduction needs, and what it does not cover.**
- *Weights.* Kyng–Zhang's instances carry polynomially bounded integer weights. Within's
  observation weights realize them exactly. An unweighted panel must repeat an observation `w`
  times, which multiplies the size by the weight range, so `Õ(s^a)` does not transfer. Unweighted
  classes are therefore **open**, not hard. The AKM panels within benchmarks are unweighted.
- *Accuracy and conditioning.* Moving from an approximate solve of within's system to one of the
  2-commodity system eliminates auxiliary variables. That is the step Kyng–Zhang handle in
  §4.2–4.4, and the eliminated blocks here are weighted firm intercepts. The step is argued from
  their lemmas, not re-proved here.

**Superclasses.** A class that contains a hard class is hard. The cases the goal listed as "not
covered":

- *Slopes on one side, intercept only on the other*: hard by Claim 1.
- *Several slopes per level*: hard. A design whose extra covariates are zero is the one-slope
  design after the kernel rule (A.9) drops the unidentified columns.
- *Three or more factors*: hard when two of them carry Claim 1's structure. A one-level third
  factor is collinear with the intercepts and drops out.
- *Different covariates on the two sides* (experience on workers, tenure on firms): hard. Equal
  covariates are a special case.

### 3.2 Status of each class

| Class | Status | Reason | Collected panels |
|---|---|---|---|
| One factor, any slopes | not hard | block diagonal | — |
| Two factors, intercepts only, plus factors with O(1) levels (year) | **not hard (E)** | eliminating one factor leaves a Laplacian (A.8). An `r`-level factor adds rank `r`, so `r + 1` Laplacian solves at `Õ(n log κ)` | AKM intercepts (mobility, sorting) |
| Three or more large intercept-only factors | **open (O)** | rows `e_a + e_b + e_c` are not a GSBM with `d = 1`. Kyng–Zhang's gadget needs coefficients `(1, 1, −2)` | fixest 3FE, random 5-FE, BACI, gravity, the patch spike's 3-way designs |
| Two factors, a slope on at least one, observation weights | **hard (H)** | Claims 1–2 | #614's weighted cells; this document's weighted `akm_slopes` cells, 10^U(−1, 1) and 10^U(−6, 6) (§6.1); `hard-cases.toml`'s weighted-spread (§6.2) |
| The same, unweighted | **open (O)**, hard up to the weight range | the reduction's size grows with the weight range | AKM near-shared year, experience + tenure, independent, firm-only, worker-only |
| The above plus more factors or slopes | as the class it contains | superclass | AKM with year (10 levels) |

C2's allowance is the same for H and O. Nothing proves O easy, so the contract may not demand
more there. If a class in O is shown easy, it moves to E and gets the stricter rule.

The near-null ε-modes (one term's covariate close to an affine function of the other's) are
where κ grows inside these classes. The class decides what the contract allows. ε decides where
a given instance sits.

## 4. What a run records

Every term is computed from these quantities. Each is recorded today or can be recorded with
existing hooks.

| Quantity | Symbol | Where it comes from |
|---|---|---|
| Iterations to the certified stop at `tol` | `k` | `SolveResult.iterations`, `converged` (the audit, §5.3) |
| Best certified backward error by iteration | history | LSMR's per-iteration `Progress` and the audits. Needed only for runs that end uncertified |
| The Jacobi reference's `k` on the same input | `k_J` | one more run with `PreconditionerConfig.Diagonal` |
| Setup time; setup peak bytes above the loaded data | `T_s`, `P_s` | `time_setup`; tracking allocator or peak RSS |
| Values stored in every factor and coarse block | `F` | the coarse factor's report, approx-chol's factor sizes |
| Coarse dimension | `m` | `Z`'s or `W`'s live columns (`WITHIN_TRACE_COARSE`, the deflation report) |
| Size, design, near-collinearity | `n`, class, ε | the generator; ε also as the deflation's fit ratio `‖δ‖/‖fz − mean‖` |

A **ladder** is one generator with its parameters fixed (design, mobility, sorting, ε, seed
family), solved at at least three sizes spanning at least 16×. An **ε-ladder** fixes `n` and
varies ε.

## 5. The parameters and their sources

None is fitted to the collected data.

| Parameter | Value | Source |
|---|---|---|
| Polylog degree in `P(n) = (ln n)^{3/2}` | 3/2 | The easy side of Kyng–Zhang is `Õ(n)`, which leaves the polylog degree open. Approximate elimination (Kyng & Sachdeva 2016) reaches a constant relative condition number with `O(m log³ n)` fill. Within holds its factors to linear fill (approx-chol's budget, the coarse factor's `L ≤ n_obs`). Sampling a factor down by `q` raises the relative condition number by about `q` (heuristic), and Krylov iterations scale as its square root: `(log³ n)^{1/2}`. The same `P` bounds C3, so total cost stays within `n · P(n)²` |
| Jacobi reference `k_J` | measured | Chebyshev's bound `k ≤ ½√κ ln(2/tol)` for diagonally preconditioned LSMR. Kyng–Zhang permit `poly(κ)` cost, and Jacobi pays `√κ`. The reference is within's own bottom rung (§3.2) |
| One decade over the second half (stall) | 1 decade, half | A steady linear rate `q` iterations per decade gains `t/q ≥ 1` decade in `[t, 2t]` once the first decade is reached at `t ≥ q` |
| `τ` | 0.04 | The only measured variation of within's otherwise bit-identical iteration counts: ±12 at 298 iterations (4%) from `S`'s summation order (#612). For peaks and times, the recorded round-to-round spread replaces it |
| Ladder span | ≥ 3 sizes, ≥ 16× | Over 16× at these sizes `P` allows 1.35×, clear of `τ`. Over 4× it allows 1.17×, where one noisy size could decide |
| Declared budgets | `L ≤ n_obs` | the coarse factor's budget in the code (#607, #625) |

## 6. Classification of the collected variants

`k` is the certified iteration count. The class is the panel's (§3.2). "Jacobi" is `k_J` at the
same size. Verdicts are per run (C1) and per ladder (C2, C3). A variant measured at fewer than
three sizes, or over less than 16×, gets per-run verdicts only and is marked *ladder short*.

### 6.1 Ladders

**Jacobi reference `k_J`** (*campaign*). Near-shared year (ns), ε = 1e-3:

| Panel | 50k | 250k | 1M | 3M | 4M |
|---|---|---|---|---|---|
| mob 0.001 ns | | 1,884 | 1,925 | | 3,181 |
| mob 0.05 ns | 2,953 | 2,524 | 5,626 | | 9,577 |
| sorting 1e4 ns | | 768 | 718 | | 1,000 |
| mob 0.001 et | | 160 | 249 | | 326 |
| mob 0.05 et | | 279 | 411 | 549 | 678 |

**n-ladders.** Each `k` row covers the sizes listed. "Polylog" is `k(n_1)·P(n)/P(n_1)` at the
largest size where the verdict is decided. All runs are certified.

| Variant (source) | Panel (class) | Sizes | `k` | C2 | C3 | Verdict |
|---|---|---|---|---|---|---|
| Fixed Schwarz (#611) | sorted ns (O) | 250k / 1M / 4M / 10M | 271 / 465 / 381 / 387 | 1M: 465 > polylog 318, ≤ Jacobi 718 | base peak flat (1.09×) | meets |
| Fixed Schwarz (*campaign*) | sorted ns (O) | 250k / 1M / 4M | 288 / 532 / 359 | 1M via Jacobi (718) | setup time/obs 0.49 / 0.78 / 1.02 µs: 2.07× against 1.35 | **breaks C3** |
| `Adaptive` (*campaign*) | sorted ns (O) | 250k / 1M / 4M | 293 / 355 / 361 | 1M via Jacobi | setup time/obs 2.04× | **breaks C3** |
| Climb, rigid declined (#611 base) | sorted ns (O) | 250k–10M | 298 / 463 / 665 / 444 | 4M: 665 > 403, ≤ Jacobi 1,000 | — | meets |
| Fixed `Coarse`, declines to Schwarz (*campaign*) | sorted ns (O) | 250k / 1M / 4M | 288 / 532 / 359 | via Jacobi | setup time/obs 1.88× | **breaks C3** |
| Component gauges (#612 Q1) | sorted ns (O) | 250k–10M | 276 / 362 / 399 / 302 | via Jacobi | end peak/obs 1.20 / 1.39 / 1.49 vs 1.22 / 1.41 / 1.54 | meets (C3 by 1–3%) |
| Aggregates θ = 0.01 (#612 Q2) | sorted ns (O) | 250k / 1M / 4M (10M declines) | 87 / 97 / 97 | polylog | end peak/obs 1.86 vs 1.41 at 4M; 10M allocates 18.1 GB (2.5× base) before `OverBudget` | **breaks C3** |
| Raw + pairs, mean origin (#614 Q1) | sorted ns (O) | 250k–10M | 190 / 233 / 227 / 232 | 1M via Jacobi (233 > 223·1.04 = 232); polylog after | flat | meets |
| Raw + pairs, memory round (#614) | sorted ns (O) | 250k–10M | 177 / 233 / 226 / 230 | 1M via Jacobi | flat | meets |
| Raw + pairs + aggregates (#614 Q3) | sorted ns (O) | 250k / 1M / 4M | 70 / 84 / 86 | polylog | end peak/obs 1.82 vs 1.41 | **breaks C3** |
| Caller-coordinate pairs + rung (#614 final) | sorted ns (O) | 250k–20M | 118 / 127 / 101 / 71 / 71 | polylog | end peak −1 to −13% vs base | meets |
| Fixed Schwarz (#612 tension, 3 rounds) | mob 0.001 ns (O) | 250k / 1M / 4M | 1,951 / 4,364 / 4,639 | 1M: 4,364 > max(2,286, 1,925)·1.04 | — | **breaks C2** |
| Fixed Schwarz (*campaign*) | mob 0.001 ns (O) | 250k / 1M / 4M | 1,980 / 3,327 / 4,581 | 1M: 3,327 > 2,413; 4M: 4,581 > 3,308 | falls | **breaks C2** |
| `Adaptive`, the default (*campaign*) | mob 0.001 ns (O) | 250k / 1M / 4M | 2,005 / 3,326 / 4,715 | 1M: 3,326 > max(2,350, 1,925)·1.04 | falls | **breaks C2** |
| Climb to rigid (#611 base) | mob 0.001 ns (O) | 250k–10M | 35 / 53 / 48 / 50 | 1M via Jacobi; 10M polylog | 167–227 B/obs | meets |
| Fixed `Coarse` (*campaign*) | mob 0.001 ns (O) | 250k / 1M / 4M | 16 / 31 / 39 | via Jacobi (polylog 19 / 22) | falls; rigid columns 1.02 / 0.90 per obs (#619 tension) | meets |
| One gauge per component (#619 tension) | mob 0.001 ns (O) | 250k / 1M / 4M | 970 / 1,335 / 1,553 | via Jacobi | columns linear | meets |
| Rigid + year columns (#612 Q4) | mob 0.001 ns (O) | 250k–10M | 30 / 42 / 42 / 44 | 1M via Jacobi | +2–6% | meets |
| Fixed Schwarz (*campaign*) | mob 0.05 ns (O) | 50k / 250k / 1M / 4M | 2,846 / 2,865 / 4,617 / 8,527 | via Jacobi (5,626 / 9,577) | falls | meets |
| `Adaptive` (*campaign*) | mob 0.05 ns (O) | 250k / 1M / 4M | 2,864 / 4,608 / 8,562 | via Jacobi | falls | meets |
| Fixed `Coarse` (*campaign*) | mob 0.05 ns (O) | 50k / 250k / 1M / 4M | 42 / 48 / 51 / 57 | polylog | falls | meets |
| Climb to rigid (#614 table) | mob 0.05 ns (O) | 250k / 1M / 4M | 52 / 59 / 63 | polylog | — | meets |
| Patch spike (`akm_scale.log`) | mob 0.05 ns (O) | 1M / 3M / 10M / 30M | 50 / 51 / 65 / 50 | polylog | factor values/obs 1.24 vs 1.45; columns/obs 0.58; build/obs 1.38 vs 1.45 | meets |
| Patch spike, older configuration (`spike_scale`, `spike_100m`) | mob 0.05 ns (O) | 3M / 10M / 30M / 100M | 54 / 71 / 57 / 45 | polylog | factor values/obs 3.81 vs 1.43 at 100M | **breaks C3** |
| Patch spike (`akm_scale.log`) | mob 0.05 et (O) | 1M / 3M / 10M / 30M | 42 / 50 / 47 / 52 | 3M: 50 > polylog 48.9; within's Jacobi (549) is a different yardstick (below) | as above | meets only through a cross-harness reference; from 250k in its own harness it meets polylog (*spike campaign*) |
| Fixed Schwarz (*campaign*) | mob 0.001 et (O) | 250k / 1M / 4M | 171 / 206 / 324 | via Jacobi | falls | meets |
| Fixed `Coarse` (*campaign*) | mob 0.001 et (O) | 250k / 1M / 4M | 24 / 72 / 106 | via Jacobi | falls | meets |
| Fixed Schwarz (*campaign*) | mob 0.05 et (O) | 250k / 1M / 4M | 328 / 441 / 645 | 1M: 441 > max(384, 411)·1.04 = 427 | falls | **breaks C2** (by 3%) |
| Fixed `Coarse` (*campaign*) | mob 0.05 et (O) | 250k / 1M / 4M | 104 / 185 / 223 | via Jacobi | falls | meets |
| Fixed Schwarz (*campaign*) | mob 0.05 intercepts (**E**) | 250k / 1M / 4M | 21 / 24 / 24 | polylog | falls | meets |
| Fixed Schwarz (*campaign*) | sorting 1e4 intercepts (**E**) | 250k / 1M / 4M | 23 / 25 / 28 | polylog (28 ≤ 32) | setup time/obs 0.13 / 0.19 / 0.31 µs: 2.31× against 1.35 | **breaks C3** |
| **Patch space on level blocks** (the spike's default one-level map; *spike campaign*) | mob 0.001 ns (O) | 250k / 1M / 4M / 16M / 32M | 1 / 1 / 1 / 1 / 18 | 32M via harness Jacobi (236) | a sparse direct solve to 16M; factor 0.24–0.27 values/obs; build 0.32 → 0.39 µs/obs (1.22×); peak ≈ 200 B/obs flat | meets |
| The same | mob 0.001 et (O) | 250k–32M | 1 / 1 / 1 / 1 / 18 | 32M via harness Jacobi (99) | build 1.18×; peak flat | meets |
| The same | mob 0.05 ns (O) | 250k–32M | 46 / 50 / 78 / 44 / 44 | 4M via harness Jacobi (217) | factor 0.27–0.33 values/obs; build 0.36 → 0.50 (1.39× ≤ 1.64) | meets |
| The same | mob 0.05 et (O) | 250k–32M | 52 / 43 / 58 / 39 / 39 | polylog | flat | meets |
| The same | sorted ns (O) | 250k–16M | 259 / 248 / 165 / 264 | polylog (264 ≤ 415) | peak 237–263 B/obs flat; build 0.40 / 0.42 / 0.51 / 0.82 µs/obs, 2.05× against 1.54: at 16M the hub strength graph takes 4.5 s and `S·Z` for the hub columns 5.7 s (hubs capped at 256) | **breaks C3** (build time) |
| The same | sorted et (O) | 250k–16M | 170 / 164 / 112 / 135 | polylog | build 0.36 → 0.75 µs/obs, 2.08× | **breaks C3** (build time) |
| The same, weights 10^U(−1, 1) | mob 0.001 ns, et (**H**) | 250k / 1M / 4M | 1 / 1 / 1 both | polylog | flat | meets |
| The same, weights 10^U(−1, 1) | mob 0.05 ns (H) | 250k / 1M / 4M | 57 / 74 / 90 | via harness Jacobi (620 / 419) | build 0.36 → 0.45 | meets |
| The same, weights 10^U(−1, 1) | mob 0.05 et (H) | 250k / 1M / 4M | 60 / 61 / 72 | polylog | flat | meets |
| The same, weights 10^U(−1, 1) | sorted ns, et (H) | 250k / 1M / 4M | 319 / 344 / 238; 206 / 213 / 129 | polylog | build 0.40 → 0.60 and 0.36 → 0.54 (1.50× against 1.41 plus spread): at the edge, and the unweighted cells break at 16M | meets, at the edge of C3 |
| The same, weights 10^U(−6, 6) | mob 0.05 ns (H) | 20k / 80k / 320k | 184 / 547 / 456 | 80k via harness Jacobi (5,137) | — | meets |
| The same, weights 10^U(−6, 6) | mob 0.05 et (H) | 20k / 80k / 320k | 170 / 245 / 146 | 80k via harness Jacobi (958) | — | meets |
| The same | ε-ladder, mob 0.05 ns, 250k | ε 1e-1 … 1e-6 | 46 / 46 / 46 / 46 / 46 / 47 | flat | flat | meets |
| Patch space on within's Schwarz (`ONE=schwarz`; *spike campaign*) | mob 0.001 ns, et (O) | 250k–32M | 1 / 1 / 1 / 1 / 15; 1 / 1 / 1 / 1 / 20 | 32M via harness Jacobi (236 / 99) | columns/obs 0.021–0.024; factor 0.24–0.27 values/obs; build 1.43× / 1.42× | meets |
| The same | mob 0.05 ns, et (O) | 250k–32M | 44 / 50 / 61 / 49 / 53; 49 / 42 / 51 / 44 / 49 | polylog | factor 0.15–0.33 values/obs; build 1.47× / 1.50× ≤ 1.64 | meets |
| The same | sorted ns, et (O) | 250k–16M | 131 / 122 / 85 / 72; 23 / 23 / 24 / 21 | polylog | own build 2.35× / 2.22×; within's Schwarz build under it 2.07× by 4M | **breaks C3** |
| The same, weights 10^U(−1, 1) | mob 0.05 ns (H) | 250k / 1M / 4M | 57 / 81 / 87 | via harness Jacobi (620 / 419) | within's Schwarz build 0.20 / 0.45 / 0.69 µs/obs (3.45×) | **breaks C3** (through within's Schwarz) |
| The same, weights 10^U(−1, 1) | the other five cells (H) | 250k / 1M / 4M | 1 / 1 / 1; 59 / 60 / 68; 189 / 152 / 115; 18 / 18 / 18 | polylog | sorted: within's Schwarz build 1.84×, own build 1.46× | meets on the mobility cells; sorted **breaks C3** |
| The same, weights 10^U(−6, 6) | mob 0.05 ns, et (H) | 20k / 80k / 320k | 239 / 1,207 / 3,538; 177 / 736 / 1,298 | 320k: 3,538 > max(347, 2,064)·1.04 = 2,147; 1,298 > 602 | — | **breaks C2**: one-level Schwarz itself needs 39,430 at 20k and is uncertified after 100,000 at 320k |
| Structural deflation + Schwarz, the 4c2669d8 map (*rerun*, harness) | mob 0.05 ns (O) | 50k / 250k / 1M | 3,603 / 6,836 / 18,432 | via harness Jacobi (6,791 / 10,799 / 33,539) | stored 4.0 / 3.6 / 8.2 B/obs: 2.05× against 1.50; `W`'s columns per obs 0.67× | **breaks C3** |
| Structural deflation + level blocks, the a82fbfd5 map (*rerun*, harness) | mob 0.05 ns (O) | 50k / 250k / 1M | 200 / 191 / 416 | 1M: 416 > polylog 300, ≤ harness Jacobi | as above | **breaks C3** |
| The same (a82fbfd5's record, `gen.py` panels) | mob 0.05 ns (O) | 50k / 250k / 1M | 238 / 361 / 730 | 1M: 730 > polylog 357. No Jacobi run on these panels; on the `akm_slopes` panel of the same specification the harness reference is 33,539 | stored 6 / 10 / 13 B/obs | **breaks C3** |
| One-level Schwarz (harness) | mob 0.05 ns (O) | 50k / 250k / 1M | 6,456 / 10,776 / 26,120 | via harness Jacobi | — | meets C1–C2, as in within (above) |
| Schwarz + level blocks, no deflation (a82fbfd5 map, harness) | mob 0.05 ns (O) | 50k / 250k / 1M | 3,047 / 5,820 / 15,772 | via harness Jacobi | not reported | meets C1–C2 (C3 not recorded) |

*Setup time on the sorted cell.* Within's one-level Schwarz build grows faster than `n` per
observation on the sorting 1e4 cells, intercepts only included: 0.13 / 0.19 / 0.31 µs/obs there
and 0.49 / 0.78 / 1.02 on near-shared, at 250k / 1M / 4M. Three rounds per size vary by at most
9% (`setup_rounds.jsonl`), so the 2.1–2.3× growth is far past the allowance of 1.35× and the
spread. Every other campaign ladder stays at or below 1.18×. Every variant built on that Schwarz
inherits the break on these cells. The historical sorted-cell rows above (#611, #612, #614)
recorded peaks, not setup time per observation, so their C3 entries speak for memory only.

*Spike campaign rows.* The patch spike (`proto/patch-coarse-space`, generic binary,
`FILLSPLIT=1 COARSE=patch`, `ONE=levels` or `ONE=schwarz`) on the campaign's own cases
(`dump_spike.py`; `drive_spike.sh`, `drive_patch.sh`; `spike.log`, `spike_liverel.log`,
`spike_levels.log`, `spike_patch.log`, `spike_jacobi_ref.log`). Two things limit what these rows say:
- The spike stops at `‖Aᵀr‖/‖Aᵀb‖ ≤ 1e-8` in the true residual, computed every iteration. This is
  a check, not an estimate, but a weaker yardstick than within's audit: within's own Schwarz
  map needs 710 iterations there on mob 0.05 ns at 1M, against 4,617 in within. The rows are
  judged by the polylog branch, inside the harness, and no count here compares with within's.
- The spike marks an unknown dead when its Schur diagonal is below 1e-12 of the largest diagonal
  anywhere. That maximum grows with `n`, so at 4M on mob 0.001 near-shared the rule kept 8,507
  live unknowns where a per-column rule (the diagonal against the column's own norm, `LIVEREL`,
  a probe added to the spike) keeps 97,501. The masked unknowns go unsolved and the residual,
  masked alike, cannot see them. The rows above use the per-column rule. Every iteration count
  is unchanged by it; the coarse space grows to cover the restored unknowns.
- The spike had no observation weights. A probe adds them (`spike_weights.patch`): each row's
  values and response scaled by `√w`, each level's slope centred and normed with the weights, as
  within orthogonalizes, and the weights passed to within's Schwarz. Constant weights reproduce
  the unweighted counts, and the eliminated term's projection stays idempotent to 1e-16 under
  random weights. The weighted panels are run_one.py's cases with seeded weights, 10^U(−1, 1)
  and 10^U(−6, 6), the second the spread of `hard-cases.toml`'s weighted case.
- The harness has no scalar `Diagonal`. Its Jacobi reference is the level-block map with no
  coarse space (`ONE=levels COARSE=none`, `spike_jacobi_ref.log`), at least as strong as
  `Diagonal`. A verdict that meets through it would meet against `Diagonal` too; a C2 break
  against it is provisional. Where a reference only had to clear a threshold it was run to a
  budget just above it.
- Two one-level maps were measured under the same coarse space: the level blocks, the spike's
  default, and within's Schwarz (`ONE=schwarz`). They differ where within's Schwarz does:
  its build grows superlinearly on the sorted cells and on weighted mobility 0.05, and under
  weights over 12 decades it degrades past the level blocks by an order of magnitude.

*Harness rows.* `deflation_benchmark` runs its own LSMR loop to the true residual, and it needs
2–4× within's iterations for the same map: one-level Schwarz takes 6,456 there at 50k, against
2,846 in within (*campaign*). Harness rows are therefore judged only against the Jacobi
reference run in the same harness, on the same panel files (`DEFL_DIAG`, a one-line switch added
for the run and removed after; `prototypes/convergence-contract/rerun*.txt`). At a budget of
20,000 both one-level Schwarz and Jacobi were censored at 1M (best 3.8e-8 and 8.2e-8). C1's
rule repeats both with a larger budget: at 60,000 they certify in 26,120 and 33,539
(`rerun_1m_60k.txt`). The deflated run, repeated alongside, took 18,348 against 18,432 before, a
0.5% spread from summation order under thread scheduling.
Stored bytes are the deflation report's `storage`. The per-row `√w·δ` adds a flat 8 B/obs
beside it. The 1M ratio is robust to the report's 0.1 MB rounding (at least 1.6×).

**ε-ladder** (*campaign*): mob 0.05 near-shared, 250k, ε from 1e-1 to 1e-6, class O.

| ε | 1e-1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 |
|---|---|---|---|---|---|---|
| Jacobi `k_J` | 529 | 2,272 | 2,524 | 1,380 | 233 | 238 |
| Fixed Schwarz | 489 | 2,461 | 2,865 | **7,605** | 187 | 183 |
| Fixed `Coarse` | 47 | 48 | 48 | 151 | **453** | 48 |

Envelope `max(k(ε_1), k_J(ε))·1.04`:
- fixed Schwarz **breaks C2** at ε = 1e-2, 1e-3 and 1e-4 (2,461 > 2,363; 2,865 > 2,625;
  7,605 > 1,435);
- fixed `Coarse` **breaks C2** at ε = 1e-5 (453 > 242).

Difficulty is not monotone in ε, as #281 found. Jacobi itself peaks near ε = 1e-3 and becomes easy
again below 1e-5, where the near-shared direction behaves as an exact null.

Per-observation peaks in the *campaign* fall with `n` because the interpreter's fixed RSS
dominates at small sizes. They rule out explosion on those ladders, and they measure nothing
finer.

### 6.2 Runs at one or two sizes, and the historical issues

Per-run verdicts (C1 and declared budgets). A *meets* here says nothing about growth.

| Variant (source) | Panel, size | Record | Verdict |
|---|---|---|---|
| Fixed Schwarz on `feature/reduced-solve`, before certified stops (#606) | four slope cells, 1M | reports converged at 1.3–6.4e-8 for tol 1e-8 | **breaks C1** (false convergence) |
| Main's ladder, uncalibrated stop (#606, #607) | mob 0.001 / 0.05 ns, mob 0.001 / 0.05 et, sorted ns, 1M | 15,105 / 19,063 / 582 / 949 / 716, certified | meets (ladder short). `k` counts the method's stop: the first certified crossing on mob 0.001 ns was at 3,609 (#607 Q4) |
| Climb to rigid at (3, 0.5) and the stall-rule sweep (#607 Q1–Q2) | 19 panels, four slope cells at 1M | 47 / 55 / 98 / 186, all certified | meets |
| `BlockDiagonal` rung (#607 Q3) | 19 panels | certified | meets |
| `BlockDiagonal` rung (#607 Q3) | constructed 8-row level, ε = 1e-6 | "preconditioner not positive definite"; Diagonal residualizes to 4.9e-23 | **breaks C1** (no certified stop where the reference has one) |
| Declined coarse build (#607 Q5) | taxi, 41.7M | 34.5 B/obs before the fix, 12.1 after; certified | meets (C3 needs a ladder; see §6.3) |
| Aggregates θ = 0.01 (#612 Q2) | mob 0.001 ns, 250k / 1M | 464 / 903 | meets (ladder short) |
| Aggregates θ = 0.02 (#612 Q2) | sorted ns, 1M and up | `E`'s factor past `n_obs` | **breaks C3** (declared budget) |
| Smoothed aggregation on assembled `S` (#612 Q2) | sorted ns, 250k / 1M | 41 / 45; peak 2.6–3.1× base | meets (ladder short) |
| GenEO, τ = 0.05–0.2 (#612 Q3) | sorted ns, 250k | `E` over budget | **breaks C3** (declared budget) |
| GenEO, τ = 1e-5–1e-10 (#612 Q3) | sorted ns, 250k | 237–265 | meets |
| Krylov recycling, 30 Ritz vectors (#612 Q5) | sorted ns, 1M, batch of 8 | 89–133 per later RHS; peak +31% | meets (ladder short) |
| Raw basis, origin zero (#614 Q2) | sorted ns, 250k / 1M | 380 / 406 | meets (ladder short) |
| Raw basis, origin years + 2000 (#614 Q2) | sorted ns, 250k / 1M | > 3,000, uncertified | **breaks C1** (censored; Jacobi certifies in 768 / 718, *campaign*) |
| Raw basis without same-effect pairs (#614 Q1) | sorted ns, every size | > 2,700, uncertified | **breaks C1** (censored; Jacobi certifies in 768–1,000) |
| #614's cells untested before (weighted, two near-shared covariates, two slopes per term, firm-only, worker-only, nlswork) | 250k–1M, 20M | all certified (e.g. weighted ns 1M 571 → 116) | meets (ladder short) |
| Fixed `Coarse` and the climb in #619's stack-C campaign | four slope cells, 1M; 19 panels | 49 / 57 / 87 / 194, certified | meets |
| `Coarse` with only ≥ 2-firm components' columns (#619 tension) | mob 0.001 / 0.05 ns, 1M | 3,712 / 5,385 | meets (one size). It is worse than Jacobi (1,925) on mob 0.001, which only a ladder can count against it |
| `Coarse` with `S₀` block-diagonal per component (#619 tension) | same | 1,400 / 3,462 | meets (one size) |
| `Coarse` with liveness at rounding slack (#619 6c, before the rework) | mob 0.001 / 0.05 et, 100k | PCG unconverged at 3,000; Schwarz alone 237 | **breaks C1** (censored; Jacobi was not run on these 100k inputs, but it certifies the same cells at 250k in 160 / 279, *campaign*; the map's entries reached 1e29) |
| Woodbury correction for wide levels (#619 6e) | hub200, mob 0.05 ns | 41 iterations with a dense `U` of 19.5 values/obs | **breaks C3** (past the factor's `n_obs` budget) |
| Bordering the same wide level (#619 6e) | hub200 | declines, then Schwarz in 2,918 | meets (one size) |
| Structural deflation + Schwarz, before level blocks (4c2669d8; harness, maxit 3,000) | mob 0.05 ns, 50k / 250k / 1M | uncertified at 3,000 at every size | meets C1. Censored, and the harness Jacobi reference does not certify within 3,000 either (6,791 / 10,799 / 33,539), so C1's rule repeats both with a larger budget. At 20,000 it certifies at every size (§6.1). The ladder breaks C3 |
| Structural deflation, declined (4c2669d8) | mob 0.05 / 0.001 et, sorted et | `FarLimit` / `NoLimit`; the fallback converges (332 at 1M) | meets |
| Patch spike, Schwarz + patch, 17-design matrix (`logs/matrix5.log`) | 3-FE, k-FE, expander, chain, grid, hub, AKM; one size each | all reach 1e-8 in the true residual; never worse than Schwarz alone | meets (ladder short) |
| `hard-cases.toml` (#660), its 9 cases, each response column solved singly (*campaign*, `run_hard.py`) | 20k rows (singletons 5k), 37 columns | every column certified under `Diagonal`, `Additive`, `Coarse` and `Adaptive`. The zero and in-span columns, and every singletons column, exit at 0. Scaling by 1e±150 leaves the counts unchanged | meets C1 |
| The same: near-shared-tight, ε = 1e-7 | 20k | Jacobi 242–291, Schwarz 84–88, `Coarse` 50–57 | meets |
| The same: disconnected (mobility 0.001, experience + tenure) | 20k | Jacobi 35–36, Schwarz 36, `Adaptive` 43–48, `Coarse` 5 | meets |
| The same: weighted-spread, weights over 12 decades | 20k | 12,599–13,901 for every rung; `Coarse` declines to Schwarz | meets C1. Every rung pays what Jacobi pays; the patch space's weighted ladders are in §6.1 |
| within's rungs, weights 10^U(−1, 1) (*campaign*, `results4.jsonl`; stopped when the work turned to the patch space) | mob 0.001 / 0.05 / sorted ns, 250k / 1M | Jacobi 8,042 / 3,857, 5,556 / 11,539, 823 / 1,136; Schwarz 7,716 / 8,885, 13,025 / 13,824, 362 / 494; `Coarse` 22 / 87, 51 / 73, 362 / 494 (declines on sorted) | meets C1 (ladder short). Weighted Schwarz's setup on mob 0.05 rose 0.20 → 0.43 µs/obs |
| Patch spike on the same 37 columns (*spike campaign*, `hard_to_spike.py`, `spike_hard.log`; the spike's yardstick, §6.1) | 20k | every column with a nonzero projected response certifies: near-shared-tight 67–76, disconnected 1, duplicate / extreme-scales / k13 / one-column 64–122. On the same columns the harness's one-level Schwarz needs 77 / 122 and its level-block Jacobi 197 / 384 (`spike_hard_ref.log`) | meets C1 |
| The same: weighted-spread (12 decades) | 20k | 1,005–1,110, against the harness's Schwarz 6,091–6,678 and level-block Jacobi 5,826–9,194 | meets C1 |
| Patch space on level blocks, the same columns (`ONE=levels`, `spike_hard_levels.log`) | 20k | every column with a nonzero projected response certifies: near-shared-tight 189–198, disconnected 1, duplicate / extreme-scales / k13 / one-column / mixed-batch 173–362, weighted-spread 1,083–1,373. The harness's level-block Jacobi alone needs 197 / 384 on the first two kinds and 5,826–9,194 on weighted-spread | meets C1 |
| The same: zero projected response (mixed-batch's zero and constant columns, every singletons column) | 20k, 5k | the spike's driver has no zero-rhs exit: it ends at iteration 0 uncertified, where within exits at 0 with the exact answer | **breaks C1** in the spike's driver, not in the patch space; a port takes within's exit |
| Shared covariate, old `Additive` / `Diagonal` (#281) | 500k, tol 1e-10 / 1e-12 | capped at 3,000 / 20,000 on SHARED z1/z1 and ε = 1e-6, 1e-3, on both rungs | **breaks C1** on the issue's own reading ("will not converge at all"). Both rungs are censored, and the old code cannot be rerun to apply C1's reference rule |
| The same (#281), converged entries | 500k | e.g. independent 139 / 147 | meets |
| Grounded slope-pair components, old Schwarz (#290) | shared_year, 100k | `converged = true` after 5,663 with demeaning error 3.6 | **breaks C1** (false convergence) |
| Ridge off (#297) | worker / firm / year, year as slope | stop refused at 159, no certified result | **breaks C1** (no history, no reference) |
| Gauge projected, or ridge 1e-10 (#297) | same | 40, certified | meets |
| Fused exact block (#367) | 1M band | refuses (63–127M nonzeros, 247 s) | **breaks C3** |
| Cluster blocks (#367) | 100k–1M | 0.7–1.8× the operator's nonzeros | meets (one size) |
| Old Schwarz rung (#367) | 100k mob 0.05 et | > 2,000, uncertified, no reference recorded | **breaks C1** (no history, no reference) |

### 6.3 Where the definition and the preference might disagree

The two bullets of the goal hold everywhere:

- Every run whose residual stopped progressing, or that never certified, breaks C1.
- Every ladder that grows polylogarithmically at linear setup meets C2 and C3: the mobility 0.05
  intercept cell, `Coarse` on mobility 0.05, and the patch spike on the four mobility cells (to
  4M in the *spike campaign*, to 30M on mobility 0.05 in its own log).

The cases below are where a reader might expect another verdict.

1. **One-level Schwarz meets C2 on mobility 0.05 near-shared and on the sorted cell** (2,865 /
   4,617 / 8,527 iterations, 288 / 532 / 359). Within's issues call these cells stalled. The
   residual never stops progressing, though, and Jacobi pays as much or more (2,524 / 5,626 /
   9,577; 768 / 718 / 1,000). On a class that is not known to be easy, that is the price the
   contract allows. The preference agrees: it asks for no stall and controlled growth, not for a
   level. The same Schwarz breaks C2 on mobility 0.001 (§6.1) and on the ε-ladder, and C3 on
   the sorted cell (item 7).
2. **Rigid `Coarse` is not an explosion.** On low mobility its coarse dimension is close to the
   firm gauge space: 6,332 / 25,772 / 90,796 columns at 250k / 1M / 4M, 26–46k columns on 50–60k
   unknowns at 1M (#619 tension). This is linear in `n`, so C3 holds. The preference objects to
   an *uncontrolled* growth paid to keep iterations flat. A coarse space that is a fixed fraction
   of the unknowns is large, but not uncontrolled.
3. **Onsets far below any budget.** Two variants break C3 on a per-observation growth rate,
   though small in absolute terms:
   - structural deflation's stored blocks, 6 → 10 → 13 B/obs from 50k to 1M in the original record
     and 4.0 → 3.6 → 8.2 in the rerun (2.05× where 1.50× is allowed);
   - the patch spike's older coarse factor, 0.035 → 0.197 values/obs from 30M to 100M, where the
     budget is 1 value/obs.

   The preference speaks of an "uncontrolled explosion". The contract reads superlinear growth
   as the start of one: it is the measurable form of "uncontrolled". A reader who wants only
   budget breaches to count would classify both as meeting.
4. **Waste at a fixed size is not a convergence matter.** A declined coarse build at 34.5 B/obs
   against Schwarz's 12.1 (taxi, #607 Q5), or +8% end peak on sorting 1e4 experience + tenure
   (#607), is setup paid for nothing. The contract judges growth with `n`, so it does not see
   either. They belong to the no-regression promises in each issue's acceptance.
5. **Single sizes cannot show failure to scale.** `Coarse` with only ≥ 2-firm columns needs
   3,712 iterations where Jacobi needs 1,925. At one size C2 has nothing to compare, so the run
   meets C1 and nothing more.
6. **Verdicts within a few percent of the envelope.** These follow `τ = 0.04` exactly:
   - one-level Schwarz on mobility 0.05 experience + tenure at 1M breaks: 441 against
     max(384, 411)·1.04 = 427;
   - the patch spike's older experience + tenure ladder exceeds polylog at 3M by 2% and meets
     only against within's Jacobi, a different yardstick; its *spike campaign* ladder from 250k
     meets outright (§6.1);
   - component gauges' end peak meets by 1–3% at every size.

   A second seed per ladder (a measured `τ`) would settle these. The definition does not move
   with them.
7. **Setup growth that buys nothing.** Within's one-level Schwarz build grows 2.1–2.3× per
   observation over 16× on the sorting 1e4 cells, the intercepts-only cell (class E) included,
   and reaches about 1 µs/obs at 4M (§6.1). It buys no iterations: the sorted intercept cell
   needs 23 / 25 / 28 either way. The preference names an explosion "paid only to keep
   iterations flat"; this growth is paid for nothing. The contract breaks it anyway, because C3
   measures setup growth whatever it buys, and on an easy class the attribution rule calls it the
   method's failure. A reader who takes the preference narrowly would let it pass at this size.

## 7. The gap

**Closest to meeting the contract: the patch coarse space on level blocks**, the spike on
`proto/patch-coarse-space` in its default configuration: a level-block one-level map, deflated by
local patch columns plus hub, rigid and condensed global columns, factored by a sparse LDLᵀ.

- C1: every run certifies, the 37 `hard-cases.toml` columns included, except the columns whose
  projected response is zero, where the spike's driver lacks the zero-rhs exit within has.
- C2: it meets on every ladder measured. These are the six unweighted cells to 16M (the four
  mobility cells to 32M), all six cells with weights over two decades to 4M, mobility 0.05 with
  weights over twelve decades to 320k, and the ε-ladder at 46–47 iterations throughout. Most
  ladders meet on polylog growth alone. Four meet through the harness's Jacobi: mobility 0.001
  at 32M, where the direct solve gives way to 18 iterations; mobility 0.05 near-shared at 4M,
  unweighted and weighted; and the twelve-decade cells at 80k.
- C3: peak memory, factor values and columns per observation are flat on every cell, at about
  150–280 B/obs. It breaks once: its build time on the sorted cells grows 2.05–2.08× from 250k
  to 16M against 1.54×. The hub strength graph and `S·Z` over the hub columns (capped at 256)
  take 10 of its 13 s at 16M. With weights over two decades the same build grows 1.50× to 4M,
  at the edge of 1.41 plus spread.
- On within's Schwarz instead of the level blocks, the same coarse space inherits that
  Schwarz's superlinear build (sorted cells, weighted mobility 0.05) and breaks C2 under
  twelve-decade weights, where the one-level Schwarz itself stops converging.

What separates it from a verdict on within's terms:
- it is not in within, and it stops on `‖Aᵀr‖/‖Aᵀb‖`, a weaker yardstick than within's audit (§6.1);
- its global live rule masked genuine unknowns as `n` grew; the per-column rule fixes that
  without changing a count, and a port needs it, as it needs weights (`spike_weights.patch`)
  and within's zero-rhs exit;
- its sorted-cell build time breaks C3 at 16M (hub graph and hub columns' `S·Z`);
- its Jacobi references are level blocks, not `Diagonal`; its meets stand, a break would need
  rechecking;
- it has not run on the 3-FE intercept classes, weighted panels past 4M, or the sorted cells
  past 16M.

*A Neumann local test, tried and not kept.* With the window's Neumann matrix (each eliminated
level a positive semidefinite piece of `S`, assigned to one window), a partition of unity and
the local eigenvectors below τ, the patch space has a provable two-grid bound `K ≤ k₀/τ` on any
panel, hubs aside (held at zero in the local problems, an untested gap). A Neumann variant of the spike, since
discarded, measured its price under memory budgets on the coarse space, `S₀` and its factor:
mobility 0.05 near-shared needs 42 / 43 iterations at 250k / 1M against the Dirichlet test's
46 / 50, at about 3× the build, and exceeds the `S₀` budget at 4M. On the sorted cell it keeps
5,600–12,900 local columns at 250k, about one per unknown, at every window size (8–64) and τ
tried, because each firm's energy is split over workers assigned to many windows; `S·Z` alone
exceeds 8 entries per observation. The guarantee is paid for with a coarse space the size of the
problem, so the Dirichlet test stays, and the bound remains a statement about what the
heuristic approximates.

**Closest within within, as of this document's date: fixed `Coarse`**, the rigid coarse
correction, then on main as an opt-in since #626 and removed by #661.

- It meets C1–C3 on the four mobility n-ladders (50k–4M). On the sorted cell the rigid space
  declines and its fallback, one-level Schwarz, breaks C3 on setup time (1.88×).
- Per run, it meets on #606's 19 panels (#619's campaign).
- The #611 climb to the same space holds 35 / 53 / 48 / 50 iterations up to 10M.
- It breaks once: on the ε-ladder at ε = 1e-5 it needs 453 iterations, where Jacobi needs 233
  and the envelope is 242.

Structural deflation with level blocks needs fewer iterations on its cell (200 / 191 / 416 in the
harness), but it breaks C3 there, and it declines on every other slope cell. It is the second
candidate, not the closest.

What remains between these variants and the contract, and between the contract and what users
get:

0. **Within's one-level Schwarz build on the sorted cells.** Its setup time per observation grows
   2.1–2.3× over 16×, intercepts only included (§6.1, three rounds, spread ≤ 9%), and 3.45× on
   mobility 0.05 near-shared with weights over two decades. It is a method failure on class E,
   and it sits under every variant built on that Schwarz. The patch space on level blocks does
   not use it. The cause was not investigated.

1. **ε near 1e-5 (`Coarse`).** At ε = 1e-4 and 1e-6 `Coarse` needs 151 and 48 iterations, and at 1e-5 it
   needs 453. A coarse column is live when its energy past the fit exceeds 1e-10 of its energy
   before (#619, 6c rework). The near-null ε-modes' energy ratio is about ε², which is 1e-10 at
   ε = 1e-5, so the rule decides those columns at its threshold. This is a hypothesis from the
   numbers; it has not been measured. The patch space, which has no such rule, holds 44 at every
   ε.
2. **It meets the hard classes through the price allowance, not polylogarithmically.** On
   mobility 0.001 near-shared it needs 16 / 31 / 39 iterations, where polylog growth would allow
   19 / 22. On experience + tenure it needs 24 / 72 / 106 and 104 / 185 / 223. On the sorted cell it
   is one-level Schwarz: 288 / 532 / 359. Each is within Jacobi's growth, which the contract
   grants because these classes are open or hard. If a class were shown easy, these ladders would
   break there. Two collected variants meet the polylog branch outright:
   - the patch space, on most ladders of the *spike campaign* (four meet through the harness's
     Jacobi, §6.1) and on mobility 0.05 to 32M;
   - #614's final candidate with the rung: 118 / 127 / 101 / 71 / 71 to 20M on the sorted cell
     (its setup time per observation was not recorded; it builds on the Schwarz of item 0).
3. **The default breaks the contract.** `Adaptive` climbs only to Schwarz. On mobility 0.001
   near-shared it needs 2,005 / 3,326 / 4,715 iterations at 250k / 1M / 4M, against Jacobi's
   1,884 / 1,925 / 3,181 and a polylog envelope of 2,350 at 1M. That is a method failure, and it
   is what a caller gets without opting in to `Coarse`. #627, the climb to `Coarse`, would close
   it, as measured in #607 and #619. It was dropped for its setup peak (+7–29% at 1M), which is a
   no-regression line, not this contract.
4. **The patch spike shows the hardness gap's shape.**
   - Its iterations stay flat to 100M (45 in the older configuration).
   - Its coarse factor's fill then grows superlinearly: 0.035 → 0.197 values per observation from
     30M to 100M, a C3 break.
   - In the newer configuration, values per column rose from 13.9 to 30.0 between 1M and 30M,
     inside the allowance; that configuration was not run at 100M.

   Kyng–Zhang predict exactly this trade on hard classes: flat iterations paid for in fill. The
   spike is also not in within: it has its own LSMR, a true-residual stop and its own panels.
5. **Its C3 verdicts are measured, not granted by the budget, and only up to 4M.** `Coarse`
   declines `OverBudget` before it allocates past `L ≤ n_obs`, and C3 counts such a decline as
   meeting. That rule does not carry its candidacy:
   - where it built (mobility 0.001 and 0.05, both specifications, 50k–4M), its counts differ
     from Schwarz's, its peak per observation falls and its columns stay near one per
     observation. C3 holds on the measured growth;
   - where it declined (the sorted cell, reason not recorded), it is one-level Schwarz: C2
     through Jacobi's growth there, and the C3 break of item 0. Both are the fallback's verdicts,
     not `Coarse`'s;
   - above 4M the budget becomes the deciding rule. If its factor's fill turns superlinear, as
     the patch spike's did between 30M and 100M, `OverBudget` declines and the ladder falls back
     to Schwarz, which already breaks C2 on mobility 0.001 at 1M. The budget then trades a C3
     break for a C2 break, and the contract still records a break. Whether that happens is not
     measured.
6. **Not measured.** Not yet measured:
   - `Coarse` and within's other rungs above 4M, and on weighted panels past 1M (§6.2);
   - ladders on the open 3-FE intercept classes;
   - the patch space on weighted panels past 4M and on the sorted cells past 16M.

What to build follows from these, in a separate step:
- item 0 is within's one-level Schwarz build on sorted panels, before any coarse space;
- the patch space is the candidate to port, on within's Schwarz with the level subdomains (#665)
  as the top of `Adaptive`'s climb (Diagonal → Schwarz → Schwarz with the patch space), with
  within's audit as its stop, the per-column live rule, observation weights and within's zero-rhs
  exit. Its hub strength graph and hub columns' `S·Z` on sorted panels are a C3 break to resolve,
  and on that Schwarz item 0 and the twelve-decade weights become its own;
- item 1 was a rule inside `Coarse`, which #661 removed;
- item 3 is closed by the same climb;
- item 2 matters only if a class moves from O to E;
- item 5 needs a `Coarse` ladder past 4M with the factor's values per observation recorded.

## 8. Sources of the numbers

- Issues #606, #607, #611, #612, #613, #614, #619 (with its land log), #627, #660, #281, #290, #297
  and #367. Overlay tensions `numerics/*`, `systems/{setup-superlinear-above-10m, setup-peak-bimodal,
  coarse-declines-after-allocating, group-budget-assumes-few-touched}`, and `overlay/hard-cases.toml`.
- Structural deflation: commit messages of 4c2669d8 and a82fbfd5, and the ignored test
  `deflation_benchmark` (`crates/within/src/system/deflation/tests.rs`). The original runs used
  `gen.py` panels (mob 0.05 near-shared, 59,550 unknowns at 1M). The rerun in §6.1 used the
  `akm_slopes` panel of the same specification (seed 42, 53,936 unknowns at 1M), written in the
  test's format, with `DEFL_MAXIT=20000`. Its Jacobi reference came from the same test with
  `config(false)` returning `Diagonal` for that run only.
- Patch spike: branch `proto/patch-coarse-space`, `prototypes/patch-coarse/README.md` and
  `logs/{akm_scale, spike_scale, spike_100m, matrix2, matrix5}.log`. Its counts are iterations to
  1e-8 in the true normal-equation residual, in its own LSMR harness, on the `akm_slopes` panels
  (seed 42; the older configuration's 30M run used seed 43).
- *Campaign* (this document): `Diagonal`, fixed Schwarz (`Additive`), fixed `Coarse` and
  `Adaptive`, on main's extension (`python/within/_within.abi3.so`, built 2026-12-01). Panels are
  `benchmarks/suites/akm_slopes.py`, seed 42: near-shared year (ε = 1e-3 unless stated),
  experience + tenure and intercepts, at mobility 0.001 / 0.05 and sorting 1e4. Runs used tol
  1e-8, maxiter 30,000, 4 threads, one run each; iteration counts are deterministic. Peak is the
  process's maximum RSS, interpreter included. Scripts and raw results:
  `prototypes/convergence-contract/` (its README lists each script and what it writes).
- *Spike campaign* (this document): the generic binary of `proto/patch-coarse-space` at af078869,
  built in a scratch worktree, `FILLSPLIT=1 COARSE=patch` with `ONE=levels` (level blocks) or
  `ONE=schwarz`, `MAXIT=30000` (100,000 on the twelve-decade cells), on the campaign's
  `akm_slopes` cases written by `dump_spike.py` (`WLAW=w2|w12` adds seeded weights). The
  per-column live rule (`LIVEREL`), observation weights and a projection check (`WCHECK`) are a
  probe added for this document and not committed: `spike_weights.patch`. Harness references are
  `COARSE=none` with the same `ONE`. Drivers: `drive_spike.sh`, `drive_patch.sh`; logs
  `spike*.log`.
- Hard cases: `hard_cases.py` (from `origin/prototype/660-batch-rhs`, `probe-649/`) writes
  `overlay/hard-cases.toml`'s panels; `run_hard.py` solves each column singly under within's rungs
  (`hard_results.jsonl`); `hard_to_spike.py` writes them in the spike's format
  (`spike_hard*.log`). Setup-time rounds: `run_one.py` with
  `maxiter 1`, three processes per size (`setup_rounds.jsonl`).
- Kyng & Zhang 2017, *Hardness Results for Structured Linear Systems*, arXiv:1705.02944,
  Def. 1.2–1.5, Thm. 1.1, §4.2–4.4. Kyng & Sachdeva 2016, *Approximate Gaussian Elimination for
  Laplacians*, for the polylog degree.
