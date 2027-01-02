# 4. Local solves

[Overview](../0_overview.md) · [1 The problem](1_problem.md) · [2 Eliminating the largest term](2_elimination.md) · [3 Preconditioning](3_preconditioning.md) · **4 Local solves** · [5 Stopping](5_stopping.md) · [6 Slopes](6_slopes.md) · [Proofs](../appendix_proofs.md)

Chapter 3 gave every pair of terms a subdomain and a local operator, and left one question: how
to apply an approximate inverse $B_{qr}$ of that operator, for a pair with millions of levels,
cheaply. This chapter answers it. The width-2 factor of chapter 3 is a graph in disguise, the
local operator is that graph's **Laplacian**, and Laplacians have solvers that run in nearly
linear time: eliminate one side of the pair exactly, then factor what is left with **approximate
Cholesky**. `within` delegates all of this to its sibling crate
[approx-chol](https://github.com/aai-institute/approx-chol), a Rust reimplementation of the AC and
AC($k$) algorithms of [Laplacians.jl](https://github.com/danspielman/Laplacians.jl), the
reference implementation by Spielman and contributors. approx-chol takes the factor itself, never
an assembled matrix.

Intercept-only, as in chapters 1–3. Symbols follow the [glossary](../../GLOSSARY.md); the terms
of the local solver are approx-chol's ([its glossary](https://github.com/aai-institute/approx-chol/blob/main/GLOSSARY.md)).

| Symbol | Meaning |
|---|---|
| $V_{qr}$ | the pair's factor: $G_{qr} = V_{qr}V_{qr}^\top$, one column per observation |
| $\sigma$ | signature, a sign $\pm 1$ per DOF |
| $\chi = e_j - e_k$ | incidence vector of an edge $\lbrace j, k \rbrace$ |
| $L$ | Laplacian, $L = \sum_{\text{edges}} w\,\chi\chi^\top$ |
| $H$ | Schur complement of a pair block onto the side it keeps |
| $\Pi$ | a permutation: the elimination order |
| $B_{qr}$ | local solve, approximate inverse of the subdomain's operator |

---

## 4.1 A pair block is a graph Laplacian

Chapter 3 wrote a pair block through its factor: column $i$ of $V_{qr}$ is
$\sqrt{w_i}\,(e_j + e_k)$, where $j = \ell_q(i)$ and $k = \ell_r(i)$. Flip the sign of every
DOF of term $r$, a **switching** by the signature $\sigma = (+1 \text{ on } q,\ -1 \text{ on } r)$,
and each column becomes $\sqrt{w_i}\,(e_j - e_k) = \sqrt{w_i}\,\chi$: an edge between level $j$
and level $k$, of weight $w_i$. So

$$
\sigma\, G_{qr}\, \sigma = \sum_i w_i\, \chi_i \chi_i^\top = L_{qr},
$$

the **Laplacian** of a graph with one vertex per level of the pair and one edge per observation
(two observations of the same pair of levels add their weights). Equivalently: $G_{qr}$'s cross
block becomes $-C_{qr}$, the diagonal stays, and every row sums to zero, because each observation
at level $j$ of $q$ has exactly one level of $r$. Switching is its own inverse, so solving with
$G_{qr}$ means switching the right-hand side, solving with $L_{qr}$, and switching the solution
back.

The other kind of local operator, the complement of a pair with $e$ onto its kept term
(chapter 3, 3.4), is a Laplacian already
([A.5](../appendix_proofs.md#a5-a-pair-with-the-eliminated-term-gives-ss-diagonal-block)):
switched or not, eliminating $e$'s side gives the same complement, because $e$'s signs appear
twice in $C_{qe}\,\Delta_e^{+}\,C_{eq}$ and cancel.

Laplacians matter because they are the class with fast, robust solvers: Gaussian elimination on
them can be sparsified by random sampling without losing the structure (Kyng and Sachdeva, 2016;
Gao, Kyng and Spielman, 2023). Everything below is that idea, adapted to the pair's bipartite
shape.

### In the example

Switching the $(F, Y)$ block of chapter 3 negates its cross block:

$$
L_{FY} = \begin{pmatrix} 3 & 0 & -2 & -1 \\ 0 & 3 & -1 & -2 \\ -2 & -1 & 3 & 0 \\ -1 & -2 & 0 & 3 \end{pmatrix}
\quad (\text{F1, F2, Y1, Y2}),
$$

the Laplacian of the firm–year graph: F1–Y1 with weight 2 (observations 1 and 3), F1–Y2 with
weight 1, and so on. Rows sum to zero.

## 4.2 Components, and the direction a pair cannot see

A pair's graph can fall apart into **connected components**. approx-chol factors each one
separately, as one diagonal block of $B_{qr}$; the pair remains one subdomain.

Every component of a Laplacian is singular: $L\mathbf 1 = 0$ on it. Switched back, the null
vector is $+1$ on the component's levels of $q$ and $-1$ on those of $r$: adding a constant to one
term and subtracting it from the other, the unidentified direction of a two-term problem
(chapter 1, 1.4). A component like this is **floating**. Its local solve keeps that kernel: it
removes the null direction from the right-hand side, solves, and returns the solution orthogonal
to it, so $B_{qr}$ acts as an approximate pseudo-inverse. Chapter 5 shows why matching the
kernel this way is safe, and what would not be.

A level with no edge in the pair is a component of its own; with a zero diagonal (a level with no
weight) it solves to $0$.

## 4.3 Eliminating one side

A pair's graph is **bipartite**: edges only join a level of $q$ to a level of $r$, never two levels
of the same term. That makes one elimination step free of interference. Eliminating a vertex $v$
with neighbors $i$ (edge weights $w_{vi}$) and pivot $a_{vv} = \sum_i w_{vi}$ removes its star
and adds a **clique** on its neighbors, with weights $w_{vi}w_{vj}/a_{vv}$. On a bipartite graph
the vertices of one side share no edges, so eliminating all of them at once is just as exact as
one at a time, and every pivot is the vertex's original diagonal, its level weight.

![Eliminating workers from the worker–firm graph](../images/schur_eliminate_workers.svg)

What remains on the other side is the **Schur complement** $H$, again a Laplacian
([A.8](../appendix_proofs.md#a8-eliminating-vertices-of-a-laplacian-leaves-a-laplacian)): a
general graph now, with edges inside the side that record the eliminated vertices. Which side goes:

- a **pair with $e$** (complement, 3.4): always $e$'s side; $H$ is the local operator itself,
  $S$'s diagonal block on the kept term;
- a **pair of kept terms** (3.5): the larger side, which leaves the smaller system. Its vertices are
  recovered afterwards by back-substitution through their diagonal, so the local solve inverts the
  whole pair block.

Each eliminated vertex with $d$ neighbors creates $d(d-1)/2$ fill edges, which is too many for a
worker seen at a hundred firms. `within`'s default (`SchurMode::Approximate`) samples each clique
instead: a **clique tree**, a random tree on the neighbors whose expected Laplacian is the clique
(Gao, Kyng and Spielman, 2023), with $d - 1$ edges. `SchurMode::Exact` keeps the cliques.

![Schur complement: clique vs. tree](../images/schur_clique_vs_tree.svg)

*A generic example, not the running one.*

### In the example

The $(W, F)$ complement eliminates the workers. W1's star has two edges of weight 1 (to F1 and F2),
pivot 2: its clique is one F1–F2 edge of weight $1 \cdot 1 / 2 = 0.5$. W2 and W3 each have a single
neighbor, so their cliques are empty. $H$ is that one edge,
$\begin{pmatrix} 0.5 & -0.5 \\ -0.5 & 0.5 \end{pmatrix}$: $S$'s firm block, the mover edge of
chapter 2, now built one star at a time.

For the kept pair $(F, Y)$, eliminating the firms leaves one Y1–Y2 edge of weight
$(2 \cdot 1)/3 + (1 \cdot 2)/3 = 4/3$, one term per firm: F1 links Y1 (weight 2) to Y2 (weight 1),
and F2 the other way round.

## 4.4 Approximate Cholesky

$H$ is a general Laplacian, so its vertices no longer eliminate independently: removing one adds
fill that the next one sees.

![Sequential elimination](../images/ac_sequential.svg)

*A generic example, not the running one.*

**Approximate Cholesky** eliminates them one at a time anyway, and replaces each clique by a
sampled clique tree, so the fill stays near-linear in the number of edges:

![Approximate Cholesky: clique vs. tree](../images/ac_clique_vs_tree.svg)

*A generic example, not the running one.*

- **Order.** Vertices go in minimum-degree order, kept in a bucket queue of degree estimates (as in
  Laplacians.jl, GKS 2023 Algorithm 8). Blocks above 1024 vertices may first pivot their
  local minima, vertices whose degree is below their neighbors'.
- **Samples.** Each star becomes a clique tree (GKS Algorithm 6). AC($k$) first splits every edge
  into $k$ copies: denser and more accurate. `within`'s default is $k = 2$ (`split_merge`, a
  configurable default).
- **Result.** A unit lower-triangular $\mathcal L$ and a diagonal $\mathcal D$ with
  $\mathbb E[\Pi^\top \mathcal L \mathcal D \mathcal L^\top \Pi] = H$, $\Pi$ the elimination
  order: unbiased, with connectivity and the kernel kept surely. A floating component has exactly
  one zero pivot, its last vertex. The solve pins that vertex at 0, then subtracts the null
  vector's component from the result, which returns the solution orthogonal to the null vector
  (the **orthogonal gauge**, 4.2).
- **No guarantee of quality.** AC($k$) proves unbiasedness, not a bound on how well
  $\mathcal L\mathcal D\mathcal L^\top$ approximates $H$. How good the factor is shows up only in
  LSMR's iteration count, which is what chapter 3's outer iteration is there to absorb.
- **Seed.** Every random draw is keyed by the seed, the block and the star, so a factorization is
  the same whatever the number of threads.

Applying $B_{qr}$ is then a forward and a back substitution through $\mathcal L$, around the
diagonal: work proportional to the factor's nonzeros.

## 4.5 Small components are factored exactly

A component whose kept side has at most `dense_threshold` levels (default 24, configurable) skips
sampling: its
Schur complement is formed exactly and factored by dense Cholesky, by GTH elimination (Grassmann,
Taksar and Heyman, 1985), whose pivots are sums of nonnegative terms, so none cancels. At this size
the exact factor costs at most $O(24^3)$ per component. `dense_threshold = 0` samples every
component.

In the example every component is far below 24 levels, so every local solve is exact: the
approximation of this chapter only appears on real panels.

## 4.6 The whole local solve

For one pair, in order:

1. Take the pair's factor $V_{qr}$, one column per observation.
2. Split its graph into components; switch each to a Laplacian (kept pairs).
3. Eliminate one side: $e$'s for a complement, the larger for a kept pair. Exact cliques or
   clique trees.
4. Factor what is left: dense and exact up to 24 levels, approximate Cholesky above.
5. To apply: switch, substitute forward and back (and back-substitute the eliminated side of a
   kept pair), switch back, and keep each floating component's solution orthogonal to its null
   vector.

Large pairs form one at a time, the largest first, and each formed pair factors in the background
while the next forms, so only one large pair's forming transients are held at a time. Small pairs
form and factor side by side, beside the large ones. They are the pairs with the fewest cells: as
many as keep one per thread at no more cells together than there are observations. Within a pair,
components share the build's threads equally, and the solve's threads by size.

![The local solve of one pair, step by step](../images/local_solve_pipeline.svg)

---

## In the code

| Step | Where |
|---|---|
| Which pairs, each pair's factor, which operator it is, and the pair formed (`PairBlock`, `BlockShape`, `FormedPair`) | `crates/within/src/precond/schwarz/pairs.rs` |
| Forming and factoring each pair, the subdomain it becomes (`build_subdomains`, `BlockSolver`) | `crates/within/src/precond/schwarz.rs` |
| Defaults: seed 0, AC2, sampled Schur, `dense_threshold` 24, `max_linked` 64 (6.10) | `crates/within/src/config.rs` (`LocalSolverConfig`) |
| Factor-width-2 input | approx-chol `src/input/width2.rs` |
| Schur complement of the eliminated side, exact or sampled | approx-chol `src/factor/schur.rs`, `factor/block_elimination.rs` |
| Approximate Cholesky, minimum-degree order | approx-chol `src/factor/cholesky/approximate.rs`, `approximate/ordering.rs` |
| Clique trees | approx-chol `src/factor/clique_tree.rs` |
| Dense GTH Cholesky | approx-chol `src/factor/cholesky/dense.rs` |
| Floating components: projection and gauge | approx-chol `src/factor.rs` |

`within` builds against approx-chol 0.11.7 (`Cargo.lock`).

## References

**Gao, Y., Kyng, R. & Spielman, D. A.** (2023). *Robust and Practical Solution of Laplacian
Equations by Approximate Elimination*. arXiv:2303.00709. Algorithm numbers above refer to this
version. Journal version: *AC(k): Robust Solution of Laplacian Equations by Randomized Approximate
Cholesky Factorization*, SIAM Journal on Scientific Computing (2025).

**Kyng, R. & Sachdeva, S.** (2016). *Approximate Gaussian Elimination for Laplacians: Fast,
Sparse, and Simple*. FOCS 2016; arXiv:1605.02353.

**Grassmann, W. K., Taksar, M. I. & Heyman, D. P.** (1985). *Regenerative Analysis and Steady
State Distributions for Markov Chains*. Operations Research, 33(5), 1107–1116.

**Spielman, D. A. et al.** *Laplacians.jl*. https://github.com/danspielman/Laplacians.jl. The
reference implementation of AC and AC($k$), from which approx-chol reimplements the algorithms
of this chapter (clique-tree sampling, the minimum-degree order and its queue).
