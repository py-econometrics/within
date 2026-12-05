# 7. The coarse space

[Overview](../0_overview.md) · [1 The problem](1_problem.md) · [2 Eliminating the largest term](2_elimination.md) · [3 Preconditioning](3_preconditioning.md) · [4 Local solves](4_local_solves.md) · [5 Stopping](5_stopping.md) · [6 Slopes](6_slopes.md) · **7 The coarse space** · [Proofs](../appendix_proofs.md)

> **Status: design.** This chapter describes the coarse space `within` is to build. It is not in
> the library yet. Every step below is implemented in the prototype on the branch
> `proto/patch-coarse-space` (`prototypes/patch-coarse/src/bin/generic.rs`), and the numbers in
> 7.9 are that prototype's. In the library it is the top of `Adaptive`'s climb, Diagonal → Schwarz
> → Schwarz with the coarse space, on Schwarz with the level subdomains of 6.4 (7.8). An earlier,
> rigid-only coarse space was on main briefly and was removed before any release (#661).

The preconditioners of chapter 3 are **one-level**: the diagonal sees one level at a time, Schwarz
one pair of terms at a time. Each is good at directions that live inside its pieces. The
directions that make a low-mobility panel hard are the opposite: a cluster of firms joined to the
rest by a handful of movers can shift as a block at almost no cost in fit, and that shift spans
hundreds of levels and several pairs. A one-level $M$ sees each piece of the shift as stiff, and
LSMR needs many iterations to assemble it. A **coarse space** collects such directions as the
columns of a matrix $Z$ and solves for them exactly, once per iteration, on a small system. This
chapter builds $Z$ from $S$ alone, in four kinds of columns, and puts the exact solve on top of any
one-level map.

Symbols follow the [glossary](../../GLOSSARY.md); chapter 3's $M$ is any one-level map.

| Symbol | Meaning |
|---|---|
| $Z$ | coarse columns, $m_k \times n_c$, sparse |
| $S_0 = Z^\top S Z$ | coarse matrix, $n_c \times n_c$, sparse, factored once |
| $P = Z S_0^{+} Z^\top$ | coarse solve, lifted back to the kept DOFs |
| $M_2^{-1}$ | two-level preconditioner, what LSMR applies in place of $M^{-1}$ |
| $g, h$ | kept levels (a firm, a year); $(g, c)$ its DOF on channel $c$ |
| $n_g$ | the number of eliminated levels (workers) level $g$ touches |
| $s(g, h)$ | strength of the coupling between two levels |
| $\lambda_{\max}$ | largest eigenvalue of $M^{-1}S$ |

---

## 7.1 Two levels: a small exact solve on top of $M$

Given coarse columns $Z$, the coarse matrix $S_0 = Z^\top S Z$ is $S$ seen through them, and
$P = Z S_0^{+} Z^\top$ solves exactly within their span. The **two-level preconditioner** applies
the coarse solve before and after the one-level map:

$$
M_2^{-1} = (I - PS)\, M^{-1}\, (I - SP) + P .
$$

This is the balancing form of Mandel (1993), which Tang et al. (2009) compare with deflation and
the other two-level variants. Applying it to a vector $v$ costs one $M^{-1}$ and two coarse
solves:

1. $u_1 = S_0^{+} Z^\top v$, and $t = v - (SZ)\, u_1$: remove what the coarse space explains;
2. $y = M^{-1} t$: the one-level map on the rest;
3. $u_2 = S_0^{+} (SZ)^\top y$, and $y \leftarrow y + Z(u_1 - u_2)$: correct $y$ in the coarse span.

$SZ$ is stored with $Z$, so no product with $S$ is needed at apply time.

Two properties make $M_2^{-1}$ fit chapter 3's LSMR
([A.12](../appendix_proofs.md#a12-the-two-level-preconditioner)): $M_2^{-1}$ is **symmetric positive
semidefinite** whenever $M^{-1}$ is, and $M_2^{-1} S$ is the **identity on the span of $Z$**: a direction
that is a combination of coarse columns is solved in one step, however small its eigenvalue in
$S$. What remains for the iteration is how well $M^{-1}$ does on the rest. The columns should
therefore be the directions $M^{-1}$ gets wrong: the eigenvectors of $M^{-1}S$ with small
eigenvalues.

### In the example

Chapter 2's $S$ (rows and columns F1, F2, Y1, Y2) has rank 2. Section 7.4 gives it two columns,
the eigenvectors of $S$ with eigenvalues $2 \pm \sqrt 2$. They span the range of $S$, so
$P = S^{+}$, $(I - SP)$ vanishes on every right-hand side LSMR meets, and $M_2^{-1} = S^{+}$: one
iteration, whatever $M$ is.

## 7.2 Which directions are slow

On a panel, the small eigenvalues of $M^{-1}S$ come from three places, and each gets its own kind
of column:

| Where the slow direction lives | Columns | Section |
|---|---|---|
| A level coupled to a large share of all workers (a big firm, a year) | one unit column per DOF of the **hub** | 7.3 |
| A group of levels joined to the rest only through hubs | a **rigid** column per term and channel (large group), or the group's whole range (small group, **condensed**) | 7.4 |
| A neighbourhood of strongly coupled levels inside a large group | the slow eigenvectors of a **window** around it, the **patch** columns | 7.5, 7.6 |

The four kinds are found on $S$ and $M$ only, never on the response: the coarse space is built
once per solver and serves every response.

## 7.3 Hubs

A level's reach is $n_g$, the number of distinct eliminated levels among its observations: how many
workers a firm employed, how many workers a year saw. A level is a **hub** when its reach exceeds 8
times the mean reach over all kept levels; the 256 hubs with the largest reach are kept, and the
rest are treated as ordinary levels.

A hub couples, through its workers, to almost every other level, so left in place it would join
every group of 7.4 into one, and every window of 7.5 would contain it. Instead each hub DOF
becomes a **unit column** $e_{(g,c)}$ of $Z$: the coarse solve handles hubs exactly, and the rest
of the construction runs on the levels that are left. A year term with 10 levels and a few hundred
of the largest firms are typical hubs: 256 hubs with 502 columns on a 32M-row AKM panel.

A unit column's $S e_{(g,c)}$ reads every observation of every worker the hub touched, which is
most of the panel for a year. This is the costliest part of the build on panels sorted by firm
size (7.9).

In the example the mean reach is 2.5 (F1 and F2 touch 2 workers each, Y1 and Y2 all 3), so nothing
exceeds 20 and there are no hubs.

## 7.4 Groups without hubs: rigid and condensed columns

Remove the hubs. Two kept levels **share a group** when some eliminated level touches both,
directly or through a chain: the connected components of $S$'s sparsity pattern without the hub
rows and columns. One union-find pass over the eliminated levels finds them. A worker with no
weight (its $G_{ee}$ entry is 0) joins only the levels of each single observation, since it carries
no coupling.

A group is joined to everything else only through hubs, which 7.3 already put into $Z$. So
shifting the whole group, with the hubs held, costs only the group's coupling to the hubs: a slow
direction.

- **Large groups**, more than 64 levels, get one **rigid column** per kept term and channel:
  the coefficient of that channel raised by 1 on every level of the group that belongs to the term.
  For an intercept this is the group's indicator on the term's levels. For a slope it is written in
  the caller's coordinates and mapped into the solve basis of chapter 6, so a level's column reads
  $(\bar z_\ell, \lVert z_\ell - \bar z_\ell \rVert)$ on its intercept and slope DOFs.
- **Small groups**, at most 64 levels, are **condensed**: the group's block $S_{CC}$ is formed
  densely, and every eigenvector with an eigenvalue above $10^{-12}$ of the largest becomes a
  column. The columns span the range of $S_{CC}$, so the coarse solve is exact on the group up to
  its coupling to the hubs.

Small groups are many: a low-mobility panel falls apart, once its hubs are removed, into hundreds of
thousands of small groups of firms that share a few movers. On the 32M-row panel of 7.3 (mobility
0.05, experience + tenure), 381,286 small groups give 314,341 of its 325,986 coarse columns. Each is cheap: its block, its $S z$ and its share of
$S_0$ touch only the group's own observations.

### In the example

Without hubs, W1 joins F1, F2, Y1 and Y2 into one group of 4 levels, so it is small and condensed.
$S_{CC}$ is all of $S$. In the basis $a = (1, -1, 0, 0)$, $b = (0, 0, 1, -1)$ of its range,
$Sa = a + b$ and $Sb = a + 3b$, so its nonzero eigenvalues are $2 \pm \sqrt 2$, and the two
eigenvectors become $Z$: the case of 7.1.

## 7.5 Strength and windows

Inside a large group, the slow directions are local: a few dozen firms that share many movers with
each other and few with the rest. To find them, the construction cuts the group into
**windows** of strongly coupled levels and looks for slow directions in each.

**Strength.** For two non-hub levels $g \ne h$,

$$
s(g, h) = \sum_{c,\,c'} \frac{\bigl|S_{(g,c),(h,c')}\bigr|}{\sqrt{S_{(g,c),(g,c)}\; S_{(h,c'),(h,c')}}} ,
$$

summed over their channels: the coupling relative to the two levels' own diagonals, as in the
strength of connection of algebraic multigrid (Ruge and Stüben, 1987). The coupling is $S$'s
off-diagonal entry, both its parts: the direct cross-products of two kept terms at shared
observations, and minus the eliminated term's share through every worker they share. The pair is
**strong** when $s(g, h) > 0.5$.

Computing $s$ exactly costs, per worker, the square of the number of levels it touches. A worker
with more than 64 distinct kept levels therefore enters the strength only between its 64 levels
with the largest **share** of its coupling,
$\sigma_{g,w} = \bigl(\sum_{c,\,c_e} G_{ee}^{-1}[w, c_e]\; a_{(g,c),(w,c_e)}^2 \,/\, S_{(g,c),(g,c)}\bigr)^{1/2}$,
where $a_{(g,c),(w,c_e)}$ is the cross-product of level $g$'s channel $c$ with worker $w$'s channel
$c_e$. The pairs it drops are the weakest the worker makes, and the cost per worker stays bounded.

**Windows.** The strong pairs form a graph on the non-hub levels. Its connected components with at
least two levels, outside the small groups of 7.4, are cut into windows:

1. take the first level not yet in a window, in component order, as a seed;
2. grow its **core** breadth first along strong pairs, until it has 64 levels or the
   component runs out;
3. add a **ring**: the up to 64 levels outside the core with the strongest pairs into it.

Cores do not overlap; rings do. A window has at most 128 levels and about 4 on average on the AKM
panels measured. The ring lets a slow direction that crosses the core's edge be seen whole.

## 7.6 The local spectral test

For each window $w$, let $S_{ww}$ be $S$'s principal submatrix on its live DOFs, formed densely
from the observations of its levels: the **Dirichlet** block, with the rest of $S$ held at zero.
Let $M_w$ be the one-level map cut to the window (7.8). The slow directions of the window are the
eigenvectors of the pencil

$$
S_{ww}\, v = \lambda\, M_w\, v ,
$$

the directions where $S$ is small compared with what $M$ assumes. Every eigenvector with

$$
\lambda < \tau\, \lambda_{\max}, \qquad \tau = 10^{-2},
$$

becomes a **patch column** of $Z$, supported on the window. $\lambda_{\max}$, the largest eigenvalue of
$M^{-1}S$, sets the scale: it is estimated once, by 12 Lanczos steps in the $S$ inner product, so
the test does not depend on how $M$ happens to be scaled. Two filters follow:

- a direction with $v^\top S_{ww} v \le 10^{-12}\, v^\top \mathrm{diag}(S_{ww})\, v$ is a kernel
  direction of the window, which $S$ does not see either; it is dropped;
- windows overlap through their rings, so the same slow direction can come out of several. A
  column is kept only by the window whose **core** holds the level that carries most of its mass,
  $\arg\max_g \sum_c v_{(g,c)}^2$.

The eigenproblem is solved as an ordinary one: with $M_w^{-1} = Q \Lambda Q^\top$ and
$R = Q\Lambda^{1/2}$, the eigenvalues of $R^\top S_{ww} R$ are those of the pencil, and
$v = R\,y$.

**Why Dirichlet.** Replacing $S_{ww}$ by the window's **Neumann** matrix, the sum of the pieces of
$S$ that belong to the window alone, with a partition of unity over windows, gives the GenEO coarse
space (Spillane et al., 2014), whose two-level condition number is provably bounded by $\tau$ and
the number of windows a DOF can lie in, on any panel. The prototype measured it and did not keep it.
On mobility 0.05 it needs 42 / 43 iterations at 250k / 1M rows against the Dirichlet test's 46 /
50, at about 3 times the build, and exceeds the coarse factor's memory at 4M. On panels sorted by
firm size it keeps 5,600–12,900 local columns at 250k rows, about one per unknown, at every window
size and $\tau$ tried: each firm's coupling is split over workers who sit in many windows. The
Dirichlet test stays, and the GenEO bound describes what it approximates, not what it guarantees.

## 7.7 Assembling $Z$ and $S_0$

The columns of 7.3–7.6 are put side by side. Then:

1. **Null columns are dropped.** A column with $z^\top S z \le 10^{-13}\, z^\top \mathrm{diag}(S)\, z$
   is a kernel direction of $S$: harmless to LSMR and a null pivot for $S_0$.
2. **$SZ$, column by column.** Each $Sz$ is computed from the column's own support: the
   observations of its levels and of their workers. A column whose support exceeds a sixteenth of
   the DOFs uses the full product instead, in parallel.
3. **$S_0 = Z^\top (SZ)$**, its lower triangle, sparse.
4. **A sparse $LDL^\top$ of $S_0$**, in a fill-reducing (AMD) order. $S_0$ can be singular:
   overlapping rings yield nearly dependent patch columns. $S_0$ is scaled to unit diagonal, and a
   pivot below $10^{-11}$ is replaced by a huge one, so its direction is solved as zero: the factor
   acts as a pseudo-inverse there.

On the mobility panels measured, the factor holds 0.15–0.33 values per observation. The library is to
decline a coarse space whose factor would need more values than there are observations, before it
allocates, and run on $M$ alone; the prototype has no such budget.

## 7.8 The one-level map

$M_2^{-1}$ works with any symmetric positive semidefinite $M^{-1}$. The library uses one: Schwarz
with the level subdomains of 6.4, the rung `Adaptive` climbs to before the coarse space. Cut to a
window, $M_w$ is each pair's operator and each level block restricted to the window and
pseudo-inverted, at the same partition-of-unity weights. The prototype also measured **level-block
Jacobi** (6.4) as $M$; its numbers below and in 7.9 are evidence for the coarse space, not a second
configuration.

**Why Schwarz needs the level subdomains here.** The prototype measured it before the design had a
name for it: it added every kept level's block to Schwarz (`MIX`). On AKM panels at 1M rows, the
local test run against plain Schwarz finds almost none of the slow columns: condition number
663 / 740 and 98 / 111 iterations (near-shared / experience + tenure), against 167 / 118 and about
50 / 42 with the level blocks added. No channel pair holds both channels of a level, so without the
level subdomains nothing in $M$ sees their coupling (6.4).

Both measured under the coarse space:

| | Level-block Jacobi | Schwarz with level subdomains |
|---|---|---|
| Iterations, the four mobility cells, 32M rows | 18–44 | 15–53 |
| Iterations, sorted cells, 16M rows | 264 / 135 | 72 / 21 |
| Build | the coarse space alone | plus Schwarz, whose build grows faster than the rows on sorted panels |
| Weights over 12 decades, 20k–320k rows | 146–245 iterations (experience + tenure) | breaks: one-level Schwarz itself needs 39,430 iterations at 20k and does not converge in 100,000 at 320k |

Schwarz needs far fewer iterations where firms are sorted by size. What it brings with it is
Schwarz's own: its build grows faster than the rows on sorted panels, and under weights over 12
decades one-level Schwarz stops converging. Both are open in 7.9.

## 7.9 What it costs, and what is open

Measured in the prototype on `akm_slopes` panels (seed 42, worker and firm slopes, years), tolerance
$10^{-8}$, release build, 4 threads, on level-block Jacobi (Schwarz's counts at the largest sizes
are in 7.8):

| Cell | Iterations by rows: 250k / 1M / 4M / 16M / 32M | Columns per row at the largest | Peak bytes per row |
|---|---|---|---|
| Mobility 0.001, near-shared | 1 / 1 / 1 / 1 / 18 | 0.022 | 198 |
| Mobility 0.001, experience + tenure | 1 / 1 / 1 / 1 / 18 | 0.001 | 158 |
| Mobility 0.05, near-shared | 46 / 50 / 78 / 44 / 44 | 0.019 | 211 |
| Mobility 0.05, experience + tenure | 52 / 43 / 58 / 39 / 39 | 0.010 | 193 |
| Sorted by firm size, near-shared | 259 / 248 / 165 / 264 / — | 0.00004 | 256 |
| Sorted by firm size, experience + tenure | 170 / 164 / 112 / 135 / — | 0.00002 | 244 |

Iterations stay within polylogarithmic growth in the number of rows, and memory per row is flat.
Iterations of 1 are panels whose coarse space covers the whole range of $S$: the coarse solve is the
answer. Open:

- **Hub build on sorted panels.** The build per row grows 2.05–2.08 times from 250k to 16M rows,
  against 1.54 allowed by polylogarithmic growth. The hub strength pass and the hub columns' $SZ$ take
  10 of its 13 seconds at 16M.
- **Dirichlet is a heuristic.** 7.6's test has no bound of its own; the numbers above are its only
  evidence.
- **Fill at larger sizes.** An older configuration of the prototype held 45 iterations to 100M rows,
  but its factor grew from 0.035 to 0.197 values per row between 30M and 100M, the trade Kyng and
  Zhang (2017) predict for hard classes: flat iterations paid for in fill. The current configuration
  has not run past 32M.
- **Not yet measured:** designs with three or more intercept-only terms, weighted panels past 4M
  rows, sorted panels past 16M.
- **Schwarz under it.** Schwarz's build per row on sorted panels grows 2.1–2.3 times over 16 times
  the rows, and under weights over 12 decades one-level Schwarz does not converge. The coarse space
  on Schwarz inherits both.
- **Level subdomains for slope levels only.** The prototype adds a level block for every kept level,
  $1 \times 1$ ones for intercept-only terms included. On non-AKM designs that helped with
  `within`'s approximate local solver and hurt with an exact one. The library restricts the level
  subdomains to levels with slopes (#665): on Schwarz alone that gives the same iterations as
  every level (1,471 against 1,470, mobility 0.05 near-shared, 250k rows). Under the coarse space it
  is unmeasured.
- **Stop.** The prototype stops on $\lVert A_r^\top r \rVert / \lVert A_r^\top b \rVert$; in the
  library, chapter 5's certified stop decides.

---

## In the prototype

| Step | Where (`prototypes/patch-coarse/src/bin/generic.rs` on `proto/patch-coarse-space`) |
|---|---|
| Level blocks, level-block Jacobi, Schwarz with level subdomains (`MIX`), live DOFs | `node_blocks`, `OneLevel::levels`, `OneLevel::apply`, `main` (`LIVEREL`) |
| $\lambda_{\max}$ by Lanczos | `main`, before the hubs |
| Hubs, groups (union-find), strength, windows | `main` (`HUBF`, `MAXHUB`, `HCAP`, `THETA`, `CAP`, `RINGCAP`) |
| Dirichlet block of a window or group | `local_parts`, `local_block` |
| Local spectral test, one-level map cut to a window | `main` (`TAU`), `OneLevel` |
| Rigid and condensed columns | `main` (`RCUT`) |
| $SZ$, $S_0$, its $LDL^\top$ | `s_local`, `SzStore`, `Factor` (`ZNULL`, `NULLPIV`) |
| Applying $M_2^{-1}$ | `TwoLevel::apply` |

## References

**Mandel, J.** (1993). *Balancing domain decomposition*. Communications in Numerical Methods in
Engineering, 9(3), 233–241.

**Nicolaides, R. A.** (1987). *Deflation of conjugate gradients with applications to boundary value
problems*. SIAM Journal on Numerical Analysis, 24(2), 355–365.

**Tang, J. M., Nabben, R., Vuik, C. & Erlangga, Y. A.** (2009). *Comparison of two-level
preconditioners derived from deflation, domain decomposition and multigrid methods*. Journal of
Scientific Computing, 39(3), 340–370.

**Spillane, N., Dolean, V., Hauret, P., Nataf, F., Pechstein, C. & Scheichl, R.** (2014). *Abstract
robust coarse spaces for systems of PDEs via generalized eigenproblems in the overlaps*. Numerische
Mathematik, 126(4), 741–770.

**Ruge, J. W. & Stüben, K.** (1987). *Algebraic multigrid*. In S. F. McCormick (ed.), *Multigrid
Methods*, Frontiers in Applied Mathematics 3, SIAM, 73–130.

**Kyng, R. & Zhang, P.** (2017). *Hardness results for structured linear systems*. arXiv:1705.02944.
