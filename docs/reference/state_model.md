# State model

[Overview](../0_overview.md) · [Proofs](../appendix_proofs.md) · [Glossary](../../GLOSSARY.md)

A compact reference for readers who know the chapters. **States** are matrix classes, each with
its invariants; **edges** are the transformations between them, each with its domain, whether
it is exact, and how a solution maps back (its **pullback**). Code is audited against the model:
a code path with no legal edge is a bug or a missing theorem. Tags: **[exact]**; **[quality]**
(costs iterations, never correctness); **[def]** (a definitional boundary); **[open]** (missing
mathematics). Notation follows the [glossary](../../GLOSSARY.md).

## Problem

Per response $y$ (FWL: $y$ and each column of $X$):

$$
\hat\beta \in \mathrm{argmin}_\beta \lVert W^{1/2}(y - D\beta) \rVert ,\qquad
\tilde y = y - D\hat\beta .
$$

1. The fit $D\hat\beta$ is the unique $W$-orthogonal projection on rows with $w_i > 0$, so
   correctness is membership in the minimizer set: **correct mod identification** (A.1).
2. The normal equations are always consistent (A.1).
3. Intercept-only kernel: per connected component, at least (participating terms $-1$), exactly 1
   with two terms; with three or more, connectivity does not settle it (A.1). Slopes add kernel
   through collinear loadings.

## Edges on the problem

| edge | action | tag | pullback |
|---|---|---|---|
| orthogonalize | per (term, level): center slopes on the intercept, CholeskyQR2 in the $W$ inner product; $D \mapsto \tilde D = DR$; dependent directions become zero columns (dropped slopes) | exact (A.2) | $\beta = R\hat x$, once at return |
| eliminate $e$ | the sort term (most coefficients); $A_r = (I - P_e)A_k$, $b = (I - P_e)W^{1/2}y$, $P_e$ per segment | exact (A.3, A.4) | $x_e = G_{ee}^{+}A_e^\top(W^{1/2}y - A_k x)$; $\tilde y = W^{-1/2}(b - A_r x)$ where $w > 0$ |

After both, two lanes:

- **operator lane:** $A_r$, applied, never assembled;
- **preconditioner lane:** $G = \tilde D^\top W \tilde D$, read through the pair factors $V$; $S = A_r^\top A_r$ is never formed.

## States

| state | invariants |
|---|---|
| **G** | PSD; each term's own block diagonal ($w_\ell$, 1 per kept slope, 0 per dropped) (A.2); cross blocks $C_{qr}$ sums of stamps $w_i u_q(i) u_r(i)$, signed when a slope takes part |
| **P** (kept pair) | $G_{qr} = V_{qr}V_{qr}^\top$ for two kept channels, factor width 2; $S$'s block without $e$'s Schur term (A.7) |
| **H** (complement) | for $e$'s channel $c$ and kept channel $q$: $\Delta_q - C_{qc}\Delta_c^{+}C_{cq}$, factor width 2 (A.11); intercept-only, $S_{qq}$ exactly (A.5) |
| **C** | one irreducible block (connected component) of a P or H; a level without cross entries is its own |
| **GDD** | $\Lambda C \Lambda$ weakly diagonally dominant for a positive diagonal $\Lambda$; exists for every C (factor width 2, Boman et al. 2005) |
| **SDDM** | balanced after switching: a Laplacian plus a nonnegative surplus; **floating** (surplus 0, null vector $z = \Lambda\sigma\mathbf 1$) or **grounded** (positive definite) |
| **Cover** | a frustrated C's Gremban cover, an SDDM of size $2n$, two copies of each level; eliminating one side leaves $2n_k$ ($n_k$ the kept side's levels); surplus as edges or on a ground vertex (`Auto`) |
| **LDLᵀ** | $\Pi^\top\mathcal L\mathcal D\mathcal L^\top\Pi = X$ [exact] or $\mathbb E[\cdot] = X$ [sampled], $X$ the source; connectivity and kernel kept surely |
| **B** | the local solve, block diagonal over components: inverse on grounded, kernel-matched pseudo-inverse in the orthogonal gauge on floating |
| **M⁻¹** | Schwarz: $\sum_i \omega_i R_i^\top B_i R_i$ over the pairs, and with slopes the level blocks and shared covariates (6.8, 6.9), symmetric PSD (A.6); diagonal: $\mathrm{diag}(S)^{+}$; identity |

## Edges in the preconditioner lane

| edge | domain → codomain | action | tag | pullback |
|---|---|---|---|---|
| pair | G → P | restrict $V$ to two kept channels of different terms | exact | — |
| kept-pair choice | $S_{pp}$ → P | use $G_{qr}$ for $S$'s block: zeroth term of the Neumann series (A.7) | quality | — |
| complement | G → H | pair of $e$'s channel and a kept one: eliminate $e$'s side | exact, or sampled per star (`SchurMode`) | — (B acts on the kept side) |
| components | P, H → {C} | irreducible blocks | exact | block diagonal |
| scale | C → GDD | $\Lambda = \mu/\sqrt{a_{ii}}$, $\mu$ a Perron vector of the comparison matrix (Daitch–Spielman scales; inexact inverse iteration with CG); **certified** by rows within `tolerance`, a null vector closing within $\sqrt\varepsilon$, or the Perron vector within `tolerance` | exact | $x = \Lambda\tilde x$ |
| clamp | uncertified C → WDD | lift each violating diagonal to dominance under the computed $\Lambda$; warning or error (`on_failure`) | quality | — |
| switch | balanced GDD → SDDM | signature $\sigma$; plain pairs $\sigma = (+\mathbf 1_q, -\mathbf 1_r)$; floating iff every scaled row is within the rounding band | exact | $x = \sigma\tilde x$ |
| cover | frustrated GDD → Cover | Gremban cover (`within`'s route, set in `factor_config`) above `dense_threshold`; at or below it, dense factorization of the signed block as it is; alternative: signed elimination on one sheet | exact (A.11) | $x = (p - q)/2$ |
| eliminate | bipartite SDDM → SDDM on the kept side | $e$'s side (complement) or the larger side (kept pair); pivots are the original diagonals (A.8); on a cover, each eliminated level's star once per sheet, sampled independently, and the eliminated side's factor $D_e^{-1}C$ kept once, signed | exact, or sampled clique trees (unbiased, kernel kept surely; on a cover the sheets no longer mirror each other) | back-substitution |
| factor | SDDM → LDLᵀ | dense GTH Cholesky up to `dense_threshold` (24), else AC($k$) clique trees in minimum-degree order ($k = 2$); a floating block's last pivot is 0 and pinned | exact / sampled | substitution |
| pseudo-solve | LDLᵀ → B | pullbacks in reverse; floating: project $b$ off $z$, regauge the solution orthogonal to $z$ | — | is the pullback |
| recompose | {B} → M⁻¹ | the partition-of-unity sum | quality: **the** approximation locus | — |

Boundaries:

- **Scaling always exists** for a C (factor width 2). "Unscalable" means *not certified within
  the budget*: [quality], not [def]. An earlier version of this model listed a "no scaling
  exists" boundary; it cannot occur for pair blocks.
- **Several channels of one pair of terms together [open].** Every notion below C is scalar
  (balance, dominance, sampling probabilities are entries). A block on all channels of two terms
  is a matrix-weighted bipartite Laplacian with rank-1 stamps; elimination theory exists only for
  scaled-unitary weights. `within` does not need it: orthogonalization decouples a term's own
  channels (A.2), and each channel pair is its own subdomain.
- **Degenerate termini.** No channel pair: the Schwarz rung is declined and the ladder stays on
  the diagonal. `Off`: $M^{-1} = I$. Both definite, so always legal; quality only.

## Diagram

![State model, end to end](../images/state_model.svg)

Source: [`state_model.dot`](../images/src/state_model.dot), rendered with Graphviz (`dot -Tsvg`).

The clique-tree rule is undefined outside SDDM: its probabilities are the entries, so one
positive off-diagonal entry is a negative probability. That is [def], not [open]: sampling
magnitudes and signing each sample by the entry it replaces is well defined and unbiased, and is
what approx-chol's signed elimination does.

## Sampled Schur: input contract

Clique-tree sampling of Gao, Kyng and Spielman, AC($k$) (arXiv:2303.00709; SIAM J. Sci. Comput.
2025). Valid input, **SDDM**:

$$
X = X^\top ,\qquad X_{ij} \le 0 \ (i \ne j) ,\qquad X_{ii} \ge \sum_{j \ne i} \lvert X_{ij} \rvert .
$$

Step, for pivot $v$ with star weights $a := -X_{:,v} \ge 0$ and pivot $d := X_{vv}$:

$$
\mathrm{Sc}[X] = (X - \mathrm{Star}_v) + \mathrm{Clique}_v ,\qquad
\mathrm{Clique}_v = \sum_{i<j} \frac{a_i a_j}{d}\, b_{ij} b_{ij}^\top .
$$

A clique tree joins each neighbor to one later neighbor, drawn in proportion to the weights, so
the sample is a tree on the neighbors whose expectation is the clique; AC($k$) first splits each
entry into $k$ copies.

| axiom | consequence |
|---|---|
| symmetry, dominance | a zero pivot means a zero column: once per floating component, at its last vertex; no pivoting |
| off-diagonals $\le 0$ | clique weights $a_ia_j/d \ge 0$, the sampling rule is a probability, sampled weights $\ge 0$ |
| all three | closure: $X - \mathrm{Star}_v$, $\mathrm{Clique}_v$ and every sample keep the axioms, at every step, surely (A.8) |
| samples form a tree on the neighbors | connectivity, rank and kernel kept surely |
| unbiasedness | $\mathbb E[\mathcal L\mathcal D\mathcal L^\top] = X$ |

Not assumed: definiteness, connectivity, spectral conditions, an elimination order. Not
provided: any bound on quality. AC($k$) proves unbiasedness, sure preservation of rank and
kernel, and a bound on fill; a bound on the condition number is Kyng and Sachdeva's heavier
sampler.

## Kernel: the two places it matters

1. **Inside elimination**, bookkeeping only: zero pivots occur exactly at each floating
   component's last vertex; the solve pins it and restores the orthogonal gauge.
2. **Outside**, in LSMR (A.9): from a cold start the iterates lie in
   $\mathrm{range}\, M^{-1}$, and at the best point there the $M$-metric gradient is 0.

**Rule: correct (mod identification) for every $b$ $\iff \ker M^{-1} \cap \mathrm{range}\, A_r^\top = \lbrace 0 \rbrace$.**

| $\ker M^{-1}$ | outcome |
|---|---|
| $= \lbrace 0 \rbrace$ | benign |
| $\subseteq \ker A_r$ (absorbed columns on the diagonal rung; on the Schwarz rung whenever no local solve has a kernel its operator lacks, A.9 part 3) | benign |
| meets $\mathrm{range}\, A_r^\top$ (a local solve with a kernel its operator lacks, e.g. a grounded component inside the floating band) | the metric gradient vanishes, the true one does not: the audit refutes the stop, restarts, and ends in `FalseConvergence`. Fatal for that solve, but no longer silent (chapter 5) |

$\ker M^{-1}$ is the intersection of the kernels of the subdomain terms: a direction survives iff
every subdomain it touches sees it in its local solve's kernel, which only floating components
have. Grounded components (most slope pairs) only shrink it.

## Status

- **Re-checked 2026-11-30**, against `within` at `afff2667` and approx-chol 0.8.2, while
  writing chapters 1–6: orthogonalization (CholeskyQR2), the elimination of $e$ and recovery, the
  two kinds of pair operator, partition-of-unity weights, switching, the cover route
  (`FrustratedRoute::Cover(Auto)` by default, above the dense threshold), elimination of one side, minimum-degree AC2,
  dense GTH up to 24, floating projection and gauge, the audits and the kernel rule. Numbers in
  the chapters were checked numerically on the running examples.
- **Re-checked 2026-12-13**, against `within` at `684e28f6` and approx-chol 0.9.0: the cover route,
  which `within` now names rather than takes as approx-chol's default (#690); the dense threshold,
  applied per component by its kept side; and the cover: a frustrated component's cover is
  eliminated on one side, exact or with each eliminated star sampled once per sheet, leaving two
  copies of the kept side to factor, while the eliminated side's own factor is kept once, signed.
  The source files the chapters and appendix cite are where they were in 0.8.2.
- **Changed 2026-12-28** (#775): one partition-of-unity weight per subdomain, max-min fair, no longer
  $1/\sqrt{c_j}$ per DOF. Checked on about 3,000 small designs against dense matrices: A.6 parts 3 and 4
  with exact local solves, shared covariates included, and that $1/\sqrt{c_j}$ breaks part 3.
- **Not re-checked since 2026-07-11** (then against the full system): the scaling iteration's
  internals beyond its certificate, and the cover's surplus handling (`Auto`'s twist band).
- **Standard, adopted:** FWL and residual invariance; congruences (Sylvester); the grounding
  isomorphism; exact Schur closure and the clique decomposition (AC($k$) §3.1); Gremban cover
  exactness; factor width 2 ⇔ GDD (Boman et al. 2005); additive-Schwarz symmetry and
  PSD-ness; max-min fair weights (Bertsekas and Gallager 1992).
- **Open:** elimination theory for matrix-weighted bipartite Laplacians with rank-1 stamps (all
  channels of a pair of terms at once).

## References

**Boman, E. G., Chen, D., Parekh, O. & Toledo, S.** (2005). *On factor width and symmetric
H-matrices*. Linear Algebra and its Applications, 405, 239–248. doi:10.1016/j.laa.2005.03.029.

**Daitch, S. I. & Spielman, D. A.** (2008). *Faster Approximate Lossy Generalized Flow via
Interior Point Algorithms*. arXiv:0803.0988. Section 4: the scales a dominance scaling is taken
from.

**Gao, Y., Kyng, R. & Spielman, D. A.** (2023). *Robust and Practical Solution of Laplacian
Equations by Approximate Elimination*. arXiv:2303.00709. Journal version: *AC(k): Robust Solution
of Laplacian Equations by Randomized Approximate Cholesky Factorization*, SIAM Journal on
Scientific Computing (2025).

**Jia, Z., Lin, W.-W. & Liu, C.-S.** (2015). *A positivity preserving inexact Noda iteration for
computing the smallest eigenpair of a large irreducible M-matrix*. Numerische Mathematik, 130(4),
645–679. doi:10.1007/s00211-014-0677-2. The inverse iteration behind the Perron vector.

**Kyng, R. & Sachdeva, S.** (2016). *Approximate Gaussian Elimination for Laplacians: Fast,
Sparse, and Simple*. FOCS 2016; arXiv:1605.02353.
