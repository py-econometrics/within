# 1. The problem

[Overview](../0_overview.md) · **1 The problem** · [2 Eliminating the largest term](2_elimination.md) · [3 Preconditioning](3_preconditioning.md) · [4 Local solves](4_local_solves.md) · [5 Stopping](5_stopping.md) · [6 Slopes](6_slopes.md) · [7 The coarse space](7_coarse_space.md) · [Proofs](../appendix_proofs.md)

`within` removes fixed effects from a response: it computes the **demeaned response** $\tilde y$,
what is left of $y$ after the best fit by the fixed effects. Regressions with many fixed effects
need it for every variable: by the Frisch–Waugh–Lovell theorem, the coefficients $\beta_X$ of
$y = X\beta_X + D\beta + \varepsilon$ are the regression of demeaned $y$ on the demeaned columns
of $X$. This chapter sets up the problem, shows the structure the rest of `within` exploits, and
explains why the classical algorithm is slow exactly where the data is interesting.

This chapter, like chapters 2–5, is intercept-only: every term is a plain fixed effect. The
[slopes chapter](6_slopes.md) adds varying slopes. Symbols follow the
[glossary](../../GLOSSARY.md).

| Symbol | Meaning |
|---|---|
| $n$, $i$ | number of observations, an observation |
| $T$, $t$ | number of terms, a term |
| $\ell_t(i)$, $L_t$ | level of observation $i$ in term $t$, number of levels of term $t$ |
| $m = \sum_t L_t$ | number of DOFs (coefficients) |
| $D$, $\beta$ | design ($n \times m$), coefficients |
| $w_i$, $W$ | weight of observation $i$, $W = \mathrm{diag}(w)$ |
| $A = W^{1/2}D$, $G = A^\top A$ | weighted design, full Gramian |
| $\Delta_q$, $C_{qr}$ | diagonal block of term $q$, cross block of terms $q, r$ |

---

## 1.1 The fixed-effects model

A panel records $n$ observations, each classified by $T$ categorical variables. Each one, with its
coefficients, is a **term**; its values are **levels**. The model gives every level its own
coefficient and adds them up:

$$
y_i = \sum_{t=1}^{T} \beta_{t,\,\ell_t(i)} + \varepsilon_i, \qquad i = 1, \dots, n .
$$

In matrix form $y = D\beta + \varepsilon$, where the design $D$ has one column per level (one
**DOF**) and row $i$ holds a 1 in the column of each of its $T$ levels: exactly $T$ ones per row.

### The running example

A worker–firm–year panel with six observations, used in every chapter. Worker W1 moves from firm
F1 to F2; W2 stays at F1 and W3 at F2.

| Obs | Worker | Firm | Year | Weight | $y$ |
|---|---|---|---|---|---|
| 1 | W1 | F1 | Y1 | 1 | 3.2 |
| 2 | W1 | F2 | Y2 | 1 | 4.1 |
| 3 | W2 | F1 | Y1 | 1 | 2.8 |
| 4 | W2 | F1 | Y2 | 1 | 3.9 |
| 5 | W3 | F2 | Y1 | 1 | 5.0 |
| 6 | W3 | F2 | Y2 | 1 | 4.5 |

$T = 3$ terms with $L = 3, 2, 2$ levels: $m = 7$ DOFs.

## 1.2 Normal equations, and what "solved" means

The fit minimizes the weighted squared error,

$$
\min_\beta \; \lVert W^{1/2}(y - D\beta) \rVert_2^2 ,
$$

and its optimality condition is the **normal equations**

$$
G\beta = A^\top W^{1/2} y, \qquad G = A^\top A = D^\top W D .
$$

They always have a solution, and with two or more terms never just one: a constant can move
between terms (add $c$ to every worker, subtract it from every firm) without changing $D\beta$. What *is* unique is the fit
$D\beta$ on every observation with $w_i > 0$, and so the demeaned response
$\tilde y = y - D\beta$ ([A.1](../appendix_proofs.md#a1-the-normal-equations-and-their-solutions)).
`within` therefore counts a solve as correct when $\beta$ solves the normal equations, whichever
solution it is: **correct mod identification**. Its $\beta$ can differ from a tool that drops a
reference level; its $\tilde y$ cannot.

## 1.3 The Gramian, one observation at a time

$G$ is a sum with one term per observation. Write $d_i$ for row $i$ of $D$ (as a column); then

$$
G = \sum_{i=1}^{n} w_i\, d_i d_i^\top = V V^\top, \qquad V = D^\top W^{1/2} .
$$

Each column of $V$ is one observation, with $T$ nonzeros, one per term. A matrix written this way,
with at most $k$ nonzeros per column of $V$, has **factor width at most** $k$: $G$ has factor width
at most $T$ (exactly $T = 3$ in the example).
This view carries through the whole documentation. An observation's **stamp**
$w_i d_i d_i^\top$ adds $w_i$ to the diagonal entry of each of its $T$ levels, and $w_i$ to the
entry of each pair of them.

Grouping the columns by term gives $G$ a block structure:

$$
G = \begin{pmatrix}
\Delta_1 & C_{12} & \cdots & C_{1T} \\
C_{12}^\top & \Delta_2 & \cdots & C_{2T} \\
\vdots & & \ddots & \vdots \\
C_{1T}^\top & C_{2T}^\top & \cdots & \Delta_T
\end{pmatrix}.
$$

- **Diagonal blocks** $\Delta_q$ are **diagonal**: an observation has one level per term, so no
  stamp touches two levels of the same term. The entry of level $\ell$ is its **level weight**
  $w_\ell$, the sum of its observations' weights.
- **Cross blocks** $C_{qr}$ count co-occurrences: $C_{qr}[j,k]$ is the summed weight of the
  observations at level $j$ of term $q$ and level $k$ of term $r$, the weighted
  **cross-tabulation**. It is sparse: most pairs of levels never meet.

Everything later follows from these two facts. Diagonal blocks are trivial to invert (chapter 2);
cross blocks hold all the coupling, and restricted to a *pair* of terms the factor width drops
from $T$ to 2 (chapter 3).

### In the example

Rows and columns W1, W2, W3 | F1, F2 | Y1, Y2:

$$
G = \left(\begin{array}{ccc|cc|cc}
2 & 0 & 0 & 1 & 1 & 1 & 1 \\
0 & 2 & 0 & 2 & 0 & 1 & 1 \\
0 & 0 & 2 & 0 & 2 & 1 & 1 \\ \hline
1 & 2 & 0 & 3 & 0 & 2 & 1 \\
1 & 0 & 2 & 0 & 3 & 1 & 2 \\ \hline
1 & 1 & 1 & 2 & 1 & 3 & 0 \\
1 & 1 & 1 & 1 & 2 & 0 & 3
\end{array}\right)
$$

Each worker has 2 observations, each firm and year 3. $C_{WF}[\text{W2},\text{F1}] = 2$ because
W2 is at F1 twice; $C_{WY}$ is all ones because every worker is seen once in each year.

## 1.4 The interaction graph and identification

Read $G$'s off-diagonal pattern as a graph: one vertex per level, and an edge between two levels of
different terms when some observation (with $w_i > 0$) has both. Each observation's stamp is a
clique on its $T$ levels; with three terms, every observation is a triangle.

![Interaction graph of the example](../images/graph_plain.svg)

No edge joins two levels of the same term (the $\Delta_q$ are diagonal), and the example's graph
is **connected**. Its worker–firm edges alone are connected only through W1's move; the years
would connect the graph even without it.

The graph bears on **identification**, the directions of $\beta$ the data cannot pin down
([A.1](../appendix_proofs.md#a1-the-normal-equations-and-their-solutions)):

- With **two terms**, each connected component leaves exactly one: add $c$ to the component's
  levels of one term, subtract it from the other's.
- With **three or more**, a component in which $p$ terms take part leaves *at least* $p - 1$
  (shift a constant from each term to one reference term), and can leave more: connectivity no
  longer settles it.

The example has exactly $p - 1 = 2$: workers against firms, and workers against years. Now let W1
stay at F1 (observation 2 at F1 instead of F2). The graph stays connected through the years, but
every firm's workers are now stayers, so the firm effects cannot be told apart from the worker
effects: F1 against F2 becomes a third unidentified direction. None of this affects $\tilde y$,
which is unique either way.

## 1.5 The classical algorithm: MAP

The classical solver goes back to Guimarães and Portugal (2010) and Gaure (2013), and Correia
(2016) made it the workhorse of applied work (Stata's `reghdfe`). The **method of
alternating projections** (MAP) updates one term at a time, holding the others fixed. For term
$q$, each level's coefficient becomes the weighted mean of what the other terms leave unexplained
at that level:

$$
\beta_{q,\ell} \leftarrow
\frac{\sum_{i:\,\ell_q(i) = \ell} w_i \bigl(y_i - \sum_{r \ne q} \beta_{r,\ell_r(i)}\bigr)}{w_\ell} .
$$

One **sweep** updates all $T$ terms in turn; sweeps repeat until $\beta$ stops changing. Each
update solves the term's own block $\Delta_q$ exactly, which is cheap because it is diagonal. In
linear-algebra terms, MAP is block Gauss–Seidel on the normal equations.

In the example a sweep updates workers (against the current firm and year effects), then firms
(against the new workers but the old years), then years. Every update but the last uses some
stale values, and when terms are correlated, as when good workers sort into good firms, each
update partly undoes the previous one.

### Why MAP is slow where the data is interesting

For two terms, MAP is von Neumann's alternating projections, and the error shrinks by a factor
$\cos^2\theta_F$ per sweep in the long run (Deutsch, 2001, ch. 9: after $k$ sweeps the error
operator has norm exactly $\cos^{2k-1}\theta_F$). Here $\theta_F$ is the **Friedrichs angle**
between the spaces spanned by the two terms' columns, after removing what they share. In
regression terms, $\cos\theta_F$ is the largest (weighted) canonical correlation between the
worker dummies and the firm dummies, beyond the constant they share. It is set by the cross block
$C_{qr}$ relative to the level weights, and $C_{qr}$ is the one part of $G$ that MAP never looks
at.

![MAP convergence: high vs low mobility](../images/convergence_zigzag.svg)

Two labour markets, each with 6 workers and 2 firms, make the point:

- **High mobility**: every worker is seen once at each firm. A worker's two observations separate
  the worker effect from the firm effects directly. The two spaces are orthogonal
  ($\cos\theta_F = 0$), and MAP converges in **one sweep**.
- **Low mobility**: one mover; two workers stay at F1, three at F2. For a stayer, every
  observation of the worker is an observation of the firm, so the two effects are confounded, and
  only the mover separates F1 from F2. Here $\cos\theta_F = 0.91$: each sweep keeps 83% of the
  error, and 8 digits take about **100 sweeps**, for six workers.

$$
C_{WF}^{\text{high}} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \\ 1 & 1 \\ 1 & 1 \\ 1 & 1 \\ 1 & 1 \end{pmatrix}
\qquad
C_{WF}^{\text{low}} = \begin{pmatrix} 1 & 1 \\ 2 & 0 \\ 2 & 0 \\ 0 & 2 \\ 0 & 2 \\ 0 & 2 \end{pmatrix}
$$

Real worker–firm panels look like the second market, with millions of workers. With more than two
terms, any one poorly connected pair holds back the whole iteration.

## 1.6 What MAP teaches

MAP gets two things right and one wrong:

1. **A term's own block is free to solve.** $\Delta_q$ is diagonal. [Chapter 2](2_elimination.md)
   takes this step for the largest term once and exactly, instead of every sweep against stale
   values.
2. **The difficulty lives in the cross blocks.** MAP never uses $C_{qr}$, so it cannot see the
   coupling that makes it slow. [Chapter 3](3_preconditioning.md) builds a preconditioner from
   pairs of terms, where the cross blocks are, and where the factor width is 2.

---

## In the code

| Concept | Where |
|---|---|
| Terms (API: `Effect`), levels, labels | `crates/within/src/design/effect.rs` |
| The design $D$ and its coefficient layout | `crates/within/src/design.rs` |
| Each term's levels per row, in the internal row order | `crates/within/src/design/incidence.rs` |

`within` has no MAP solver; MAP is here as the baseline the design departs from.

## References

**Guimarães, P. & Portugal, P.** (2010). *A simple feasible procedure to fit models with
high-dimensional fixed effects*. Stata Journal, 10(4), 628–649.

**Gaure, S.** (2013). *OLS with multiple high dimensional category variables*. Computational
Statistics & Data Analysis, 66, 8–18.

**Correia, S.** (2016). *A Feasible Estimator for Linear Models with Multi-Way Fixed Effects*.
Working paper.

**Deutsch, F.** (2001). *Best Approximation in Inner Product Spaces*. Springer. Chapter 9, the
rate of alternating projections.
