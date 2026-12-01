# 3. Preconditioning

[Overview](../0_overview.md) · [1 The problem](1_problem.md) · [2 Eliminating the largest term](2_elimination.md) · **3 Preconditioning** · [4 Local solves](4_local_solves.md) · [5 Stopping](5_stopping.md) · [6 Slopes](6_slopes.md) · [Proofs](../appendix_proofs.md)

Chapter 2 left a reduced least-squares problem, $\min_x \lVert b - A_r x \rVert$, whose Gramian
$S$ carries all the coupling between the kept terms. `within` solves it with LSMR, an iterative
method, and this chapter is about what makes that iteration fast: a **preconditioner** $M$, an
operator that approximates $S$ but is cheap to invert. `within` tries the simplest one first, the
diagonal of $S$, and switches to **additive Schwarz** over pairs of terms when the iteration
stalls. The pairs are where chapter 1's two lessons meet: they contain the cross blocks MAP
ignores, and their factor width is 2.

Intercept-only, as in chapters 1–2; symbols follow the [glossary](../../GLOSSARY.md).

| Symbol | Meaning |
|---|---|
| $A_r$, $b$, $S = A_r^\top A_r$ | system matrix, right-hand side, Gramian (chapter 2) |
| $M$ | preconditioner, $M \approx S$ |
| $\rho_k$ | contraction ratio at iteration $k$ |
| $G_{qr}$ | pair block: $G$'s principal submatrix on the DOFs of terms $q, r$ |
| $R_{qr}$, $\Omega_{qr}$ | restriction to a subdomain, its partition-of-unity weights |
| $c_j$, $\omega_j$ | overlap count and weight of DOF $j$ |
| $B_{qr}$ | local solve, an approximate inverse of the subdomain's operator |

---

## 3.1 LSMR, and what a preconditioner does

**LSMR** (Fong and Saunders, 2011) solves $\min_x \lVert b - A_r x \rVert$ using only products
with $A_r$ and $A_r^\top$. After $k$ iterations it has the best $x$ in a **Krylov subspace**,
everything reachable from $A_r^\top b$ by $k - 1$ products with $S = A_r^\top A_r$, and each
iteration extends that subspace by one step of **Golub–Kahan bidiagonalization**, the short
recurrence that builds an orthonormal basis for it. Mathematically this is conjugate gradients on
the normal equations $Sx = A_r^\top b$, in a numerically safer form. Its normal-equation residual
$\lVert A_r^\top (b - A_r x_k) \rVert$ decreases monotonically. How fast depends on the spread of
$A_r$'s singular values, roughly in proportion to the **condition number**
$\kappa(A_r) = \sqrt{\kappa(S)}$, the ratio of the largest to the smallest nonzero singular value:
an $S$ with a tiny nonzero eigenvalue needs many iterations. Low mobility produces exactly that. In chapter 2's
example the two firms are held together by one weak edge, and a real panel has thousands of
such weakly joined groups.

A preconditioner changes the geometry. **Modified LSMR** (MLSMR) is the factorization-free
preconditioned LSMR of Arridge, Betcke and Harhanen (2014). It runs the Golub–Kahan
bidiagonalization in a weighted inner product and carries one extra vector, so that each
iteration needs a single application of $M^{-1}$ and never a factor $M^{1/2}$. The same weighted
bidiagonalization appears independently in Arioli (2013), with error-based stopping criteria.
It behaves like LSMR on $A_r M^{-1/2}$: its speed now depends on
the spread of the eigenvalues of $M^{-1}S$. A good $M$ is close to $S$ in the directions where
$S$ is small, and cheap to apply. Each iteration costs:

- one product with $A_r$ and one with $A_r^\top$ (one pass over the rows each, chapter 2),
- **one** application of $M^{-1}$,
- a few vector updates; optionally, reorthogonalization against the last `local_size` basis
  vectors, which restores orthogonality that rounding erodes (off by default).

## 3.2 The ladder: cheap first, strong when needed

A preconditioner has a **build** cost, paid once, and an **apply** cost, paid every iteration.
Many problems are easy and converge with almost no preconditioning; building a strong one for
them is waste. So the default (`Adaptive`) is a **ladder** of three **rungs**:

1. **Diagonal**: $M = \mathrm{diag}(S)$. Free to build, read off the columns of $A_r$. It
   corrects for levels of very different weight, and nothing more. (A zero diagonal entry is an
   absorbed column, chapter 2, and its coordinate stays 0.)
2. **Additive Schwarz** over pairs of terms (the rest of this chapter). It captures the coupling
   within each pair, and costs a factorization per pair to build.
3. **Schwarz with the coarse correction** (3.8), offered where the design has an anchor term. It
   reuses the Schwarz map and adds the directions in which rigid components move together.

The solve starts on the diagonal and watches the **contraction ratio** $\rho_k$, the
normal-equation residual at iteration $k$ over the one at $k - 1$. A **stall** is 4 consecutive
ratios above 0.7 (the residual shrinking by less than 30% per iteration, 4 times running; both are
configurable defaults of `Staleness`). On the
first stall, Schwarz is built, once for the solver, and the stalled response **resumes from its
current iterate** on it: nothing done on the diagonal is thrown away. The ladder is then
**settled**: later responses on the same solver start on Schwarz. A stall on Schwarz climbs once
more, to the coarse rung, built inside that run: where its space declines, the run goes on on
Schwarz, its iterations kept. Reported iteration counts sum over the rungs.

The rungs can also be chosen directly: `Off` ($M = I$), `Diagonal`, or `Schwarz` from the start;
`Coarse` builds Schwarz with a coarse correction from the start (3.8).

In the example, the diagonal rung is $\mathrm{diag}(S) = (0.5,\ 0.5,\ 1.5,\ 1.5)$ on F1, F2,
Y1, Y2.

## 3.3 Subdomains are pairs of terms

Schwarz methods (Toselli and Widlund, 2005; Xu, 1992, frames them as subspace correction) split
the unknowns into overlapping **subdomains**, solve a small problem on each, and combine the
results. MAP is one already (chapter 1): one subdomain per term, solved
exactly, one after another. Its subdomains see only the diagonal blocks, which is why it is slow.

`within` takes **one subdomain per pair of terms**. Recall the factor view of chapter 1:
$G = VV^\top$, one column of $V$ per observation, with one nonzero per term. Restrict to the DOFs
of two terms $q, r$ and each column keeps exactly two nonzeros:

$$
G_{qr} = \begin{pmatrix} \Delta_q & C_{qr} \\ C_{qr}^\top & \Delta_r \end{pmatrix} = V_{qr} V_{qr}^\top,
\qquad \text{column } i \text{ of } V_{qr} = \sqrt{w_i}\,\bigl(e_{\ell_q(i)} + e_{\ell_r(i)}\bigr).
$$

That is **factor width 2**, and it is the reason for pairs. One term is too little: width 1,
diagonal, no coupling (MAP). All $T$ terms are too much: width $T$, the original problem. Two
terms are the largest piece that keeps the cross block $C_{qr}$ (the coupling MAP ignores) and
still has width 2, the class with fast near-linear-time solvers. Chapter 4 shows why: a width-2
factor with entries $\pm 1$ is a graph's incidence matrix, and $G_{qr}$ is a graph Laplacian
(chapter 2, 2.4) in disguise.

| | Term subdomains (MAP) | Pair subdomains (`within`) |
|---|---|---|
| Factor width of the local operator | 1 (diagonal) | 2 |
| Coupling seen | none | all of $C_{qr}$ |
| Local solve | exact, trivial | approximate (chapter 4) |
| Number of subdomains | $T$ | $T(T-1)/2$ |
| Combined | one after another | all at once, in parallel |

With the largest term $e$ eliminated (chapter 2), the pairs come in two kinds: pairs with $e$,
and pairs of two kept terms.

![The example's three subdomains on the kept DOFs](../images/subdomains.svg)

## 3.4 Pairs with the eliminated term

$e$'s DOFs are no longer unknowns, so a pair $(e, q)$ cannot be solved on both terms. Instead,
its block is reduced the same way the whole problem was: $e$'s side is eliminated, leaving the
**complement onto $q$**,

$$
\Delta_q - C_{qe}\, \Delta_e^{+}\, C_{eq} ,
$$

an operator on $q$'s levels alone. In an intercept-only design this is **exactly $S$'s diagonal
block** on $q$ ([A.5](../appendix_proofs.md#a5-a-pair-with-the-eliminated-term-gives-ss-diagonal-block)).
It is a graph Laplacian on $q$'s levels, with an edge between two levels that share a level of
$e$: two firms that share a worker.

With only two terms there is one pair, $(e, q)$, and its complement is all of $S$. Schwarz is
then $S$ itself, up to the approximation of the local solve.

### In the example

- $(W, F)$ gives $S$'s firm block, $\begin{pmatrix} 0.5 & -0.5 \\ -0.5 & 0.5 \end{pmatrix}$: the
  single F1–F2 edge that is W1's move (chapter 2, 2.4).
- $(W, Y)$ gives $S$'s year block, $\begin{pmatrix} 1.5 & -1.5 \\ -1.5 & 1.5 \end{pmatrix}$: every
  worker is seen in both years, so the edge is strong.

## 3.5 Pairs of kept terms

For a pair $p = (q, r)$ of two kept terms, the operator that matches $S$ would be $S$'s own block
on the pair's DOFs. By chapter 2 it is $G$'s pair block less $e$'s Schur term $Q_{qr}$:

$$
S_{pp} = G_{qr} - Q_{qr}, \qquad
Q_{qr} = \begin{pmatrix} C_{qe} \\ C_{re} \end{pmatrix} \Delta_e^{+}
\begin{pmatrix} C_{eq} & C_{er} \end{pmatrix} .
$$

`within` does not use it. Subtracting $Q_{qr}$ ties together every pair of levels that share a
level of $e$ (two firms that share a worker, a firm and a year that share one), and the result is
in general **no longer of factor width 2**
([A.7](../appendix_proofs.md#a7-a-kept-pairs-block-of-s-and-the-block-within-uses)): the local
solvers of chapter 4 would not apply. The local operator is $G_{qr}$ instead, the width-2 block of
3.3, formed from its factor $V_{qr}$. Its inverse is the **zeroth-order term** of a Neumann
series for solving with $S_{pp}$, and it is the larger of the two: $G_{qr} - S_{pp} = Q_{qr}$ is
positive semidefinite, so the local solve sees the pair as more strongly held together than it is
once $e$ is eliminated. That costs iterations, not correctness: $M$ only steers LSMR, and the stop
is certified on the true residual (chapter 5).

<details>
<summary>The Neumann series, and the example</summary>

Factor $G_{qr}$ out of $S_{pp}$ on both sides:

$$
S_{pp} = G_{qr}^{1/2}\,(I - K)\,G_{qr}^{1/2},
\qquad K = G_{qr}^{+1/2}\, Q_{qr}\, G_{qr}^{+1/2},
\qquad 0 \preceq K \preceq I \text{ on } \mathrm{range}\, G_{qr} .
$$

$S_{pp}$ is often singular, so there is no inverse to expand; what the series gives is a
solution. On the directions $U$ where $K$'s eigenvalues are below 1,
$(I - K)^{-1} = I + K + K^2 + \cdots$, and for every right-hand side $v = G_{qr}^{1/2}u$ with
$u \in U$,

$$
x = G_{qr}^{+1/2}\,\bigl(I + K + K^2 + \cdots\bigr)\,G_{qr}^{+1/2}\, v
\quad\text{solves}\quad S_{pp}\, x = v
$$

([A.7](../appendix_proofs.md#a7-a-kept-pairs-block-of-s-and-the-block-within-uses)). Keeping only
the first term leaves $G_{qr}^{+}v$: the block `within` uses. $K$ measures how much of the pair's
coupling $e$ already explains: near 0, the zeroth-order term is nearly exact; near 1, it misses
most of $S_{pp}$. Where $K$ has eigenvalue exactly 1 the series diverges: $S_{pp}$ has a kernel
direction there that $G_{qr}$ lacks, a direction $e$ absorbs completely, and $G_{qr}^{+}$ still
acts on it.

In the example, $(F, Y)$ gets

$$
G_{FY} = \begin{pmatrix} 3 & 0 & 2 & 1 \\ 0 & 3 & 1 & 2 \\ 2 & 1 & 3 & 0 \\ 1 & 2 & 0 & 3 \end{pmatrix}
\quad (\text{F1, F2, Y1, Y2}),
$$

while $S_{pp}$ is all of $S$ (chapter 2), with diagonal $(0.5,\ 0.5,\ 1.5,\ 1.5)$. Every
off-diagonal entry of $S$ is nonzero, yet $S$ has two kernel directions; a connected matrix of
factor width 2 can have at most one, so $S$'s block is not width 2. On $G_{FY}$'s range, $K$ has
eigenvalues $0$, $0.75$ and $1$, so the series converges on two of the three directions. The
eigenvalue 1 belongs to raising all firms and all years together: free in $S$, since the workers
absorb it, but not in $G_{FY}$, which knows nothing of workers.

</details>

## 3.6 Overlap and the partition of unity

Every kept DOF lies in several subdomains: a firm level in $(e, F)$ and in each $(F, r)$. Adding
up the subdomains' corrections would count it several times. A level that touches nothing else
makes the point: each of its $c$ subdomains returns the same correction, and their sum is $c$
times too large.

The fix is a **partition of unity**. DOF $j$ in $c_j$ subdomains gets the weight
$\omega_j = 1/\sqrt{c_j}$ in each, applied on the way in and on the way out, so it counts
$c_j \cdot \omega_j^2 = 1$ times in total
([A.6](../appendix_proofs.md#a6-the-partition-of-unity-and-the-additive-schwarz-operator)).
In the example every kept DOF lies in two subdomains, so every weight is $1/\sqrt 2$.

## 3.7 Additive Schwarz

Putting it together: each subdomain restricts the vector to its DOFs ($R_{qr}$), weights it
($\Omega_{qr}$), applies its local solve ($B_{qr}$, an approximate inverse of its operator,
chapter 4), weights again, and adds the result back into the full vector ($R_{qr}^\top$):

$$
M^{-1} v = \sum_{\text{pairs } (q,r)} R_{qr}^\top\, \Omega_{qr}\, B_{qr}\, \Omega_{qr}\, R_{qr}\, v .
$$

All subdomains work **independently and in parallel**; that is what "additive" means, as
opposed to MAP's one-after-another. Because the weights sit symmetrically on both sides of each
$B_{qr}$, $M^{-1}$ is symmetric positive semidefinite whenever the local solves are
([A.6](../appendix_proofs.md#a6-the-partition-of-unity-and-the-additive-schwarz-operator)),
which is what modified LSMR requires.

What remains is the local solve $B_{qr}$: approximately inverting a width-2 block with millions
of rows, quickly. That is chapter 4.

## 3.8 The coarse correction (`Coarse`)

Local solves cannot see coupling that spans many subdomains. On low-mobility panels, levels glued by
long shared spells into rigid components move together and one-level Schwarz stalls on them.
`Coarse` adds one coarse direction per rigid component and intercept or slope, solves the coarse
system through a sparse factor, and balances it with Schwarz: $M = Q + (I - QS) B (I - SQ)$, $Q = Z
X Z^\top$, $X$ the factor's generalized inverse of $S_0 = Z^\top S Z$. Where the design has no rigid
components, or the coarse matrix or its factor is too large for the observations, it declines with a
`BuildWarning::CoarseDeclined` and runs one-level Schwarz. The default `Adaptive` ladder climbs to
the same correction on Schwarz's stall, reusing its Schwarz, where the design has an anchor term;
where the space declines there, LSMR goes on on Schwarz without a warning.

---

## In the code

| Step | Where |
|---|---|
| Modified LSMR, its bidiagonalization | `crates/schwarz-precond/src/lsmr.rs` (`mlsmr`), `lsmr/bidiag.rs` |
| The stall rule (`Staleness`, window 4, threshold 0.7) | `crates/schwarz-precond/src/lsmr.rs` |
| Rungs and the default ladder | `crates/within/src/config.rs` (`PreconditionerConfig`), `crates/within/src/precond/ladder.rs` |
| $\mathrm{diag}(S)$ and the pair blocks (`PairBlock`: kept or complement) | `crates/within/src/system/gramian.rs` |
| Subdomains, partition-of-unity weights | `crates/within/src/precond/schwarz.rs` |
| The rigid coarse space ($Z$, $SZ$, $S_0$'s factor) and the two-level map | `crates/within/src/system/coarse.rs`, `system/coarse/`, `crates/within/src/precond/coarse.rs` |
| Applying $M^{-1}$: restriction, weights, local solves, prolongation | `crates/schwarz-precond/src/schwarz/preconditioner.rs`, `local_solve.rs`, on the primitives of `domain.rs` and `prolongation.rs` |

## References

**Fong, D. C.-L. & Saunders, M. A.** (2011). *LSMR: An Iterative Algorithm for Sparse
Least-Squares Problems*. SIAM Journal on Scientific Computing, 33(5), 2950–2971.

**Arridge, S. R., Betcke, M. M. & Harhanen, L.** (2014). *Iterated preconditioned LSQR method
for inverse problems on unstructured grids*. Inverse Problems, 30(7), 075009.
doi:10.1088/0266-5611/30/7/075009. Derives the factorization-free MLSQR (section 3.2,
algorithm 2) and notes that MLSMR follows the same way.

**Arioli, M.** (2013). *Generalized Golub–Kahan Bidiagonalization and Stopping Criteria*. SIAM
Journal on Matrix Analysis and Applications, 34(2), 593–623. doi:10.1137/120866543.

**Xu, J.** (1992). *Iterative Methods by Space Decomposition and Subspace Correction*. SIAM
Review, 34(4), 581–613.

**Toselli, A. & Widlund, O. B.** (2005). *Domain Decomposition Methods: Algorithms and Theory*.
Springer.
