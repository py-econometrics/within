# 2. Eliminating the largest term

[Overview](../0_overview.md) · [1 The problem](1_problem.md) · **2 Eliminating the largest term** · [3 Preconditioning](3_preconditioning.md) · [4 Local solves](4_local_solves.md) · [5 Stopping](5_stopping.md) · [6 Slopes](6_slopes.md) · [Proofs](../appendix_proofs.md)

Chapter 1 ended with MAP: it updates one term at a time, and each update is cheap because a term's
own block of the Gramian is diagonal. This chapter takes that cheap step and does it **once,
exactly, for good**: one term, the largest, is eliminated from the problem before any iteration
starts. What remains is a smaller least-squares problem, the **reduced system**, and the rest of
`within` (preconditioning, local solves, stopping) works on it.

This chapter is intercept-only, so the orthogonal design is the design itself: $\tilde D = D$
(the [slopes chapter](6_slopes.md) says what changes). Symbols follow the
[glossary](../../GLOSSARY.md).

| Symbol | Meaning |
|---|---|
| $A = W^{1/2} D$ | weighted design, $n \times m$ |
| $e$ | the eliminated term; $A_e$ its columns of $A$, $A_k$ the kept terms' columns |
| $G = A^\top A$ | full Gramian, with blocks $G_{ee}$, $G_{ek}$, $G_{kk}$ by term set (eliminated, kept); not the pair blocks $G_{qr}$ of chapter 3 |
| $P_e$ | orthogonal projection onto the span of $A_e$ |
| $A_r = (I - P_e) A_k$, $b = (I - P_e) W^{1/2} y$ | system matrix and right-hand side |
| $S = A_r^\top A_r$ | the Gramian of the reduced system |
| $x$, $x_e$ | kept coefficients (the unknowns), eliminated term's coefficients |

---

## 2.1 One term can be solved exactly

Order the columns of $A$ as $[A_e \; A_k]$. The full Gramian splits into blocks:

$$
G = \begin{pmatrix} G_{ee} & G_{ek} \\ G_{ke} & G_{kk} \end{pmatrix}.
$$

$G_{ee}$ is **diagonal**: no observation has two levels of the same term, so two columns of $A_e$
never share a row. Its entries are the level weights $w_\ell$. If the kept coefficients $x$ were
known, the best $x_e$ would follow level by level, with no system to solve:

$$
x_e = G_{ee}^{+} A_e^\top \bigl(W^{1/2} y - A_k x\bigr),
$$

each worker's coefficient being the weighted mean of what the kept terms leave unexplained at
that worker. This is exactly MAP's update for term $e$. MAP repeats it every sweep, each time
against stale values of the other terms. `within` instead substitutes it into the problem once,
so that the iteration never carries $x_e$ at all.

($G_{ee}^{+}$ is the pseudo-inverse: a level whose rows all weigh zero gets coefficient $0$.)

## 2.2 Which term

`within` eliminates the term with the most coefficients, because it removes the most unknowns
(on a tie, the last such term; which of two equal terms goes makes no difference to the cost). In a worker–firm panel this is the worker term, often millions of
levels against thousands of firms: the iteration then runs over firms and years only.

When building the design, `within` sorts the rows by $e$'s level, so each level's rows form one
contiguous **segment**. $A_e$ is then block diagonal, one segment per level, and the projection
onto its span acts on each segment alone:

$$
(P_e v)_i = \sqrt{w_i}\; \frac{\sum_{i' \in \text{segment}(i)} \sqrt{w_{i'}}\, v_{i'}}{w_{\ell(i)}}.
$$

For $v = W^{1/2}y$ this is $\sqrt{w_i}$ times the weighted mean of $y$ over $i$'s level. So
$(I - P_e)$ **demeans by $e$**: one pass over the rows, no system to solve.

## 2.3 The reduced system

Substituting $x_e$ from 2.1 back into $\min \lVert W^{1/2}y - A_e x_e - A_k x \rVert$ leaves a
least-squares problem in the kept coefficients alone:

$$
\min_x \; \lVert b - A_r x \rVert_2, \qquad A_r = (I - P_e) A_k, \qquad b = (I - P_e) W^{1/2} y .
$$

Both are the old quantities **demeaned by $e$**: $b$ is the weighted response demeaned within each
worker, and each column of $A_r$ is a kept column demeaned the same way. Nothing is lost: the
kept coefficients of the full problem's solutions are exactly the reduced problem's solutions
([A.3](../appendix_proofs.md#a3-the-reduced-system-loses-no-solution)).

The reduced system's Gramian is the **Schur complement** of $G_{ee}$ in $G$
([A.4](../appendix_proofs.md#a4-the-reduced-gramian-is-the-schur-complement)):

$$
S = A_r^\top A_r = G_{kk} - G_{ke}\, G_{ee}^{+}\, G_{ek}.
$$

$S$ is never formed. LSMR only needs products with $A_r$ and $A_r^\top$: multiply by $A_k$, then
demean by $e$ segment by segment (or the reverse). Chapter 3's preconditioners read what they
need of $S$ (its diagonal, and pieces of it) directly from $G$.

### In the example

Worker has 3 levels, firm and year 2 each, so $e$ = Worker. The kept unknowns are F1, F2, Y1, Y2:
$m_k = 4$ instead of $m = 7$. The six observations are already sorted by worker, so the segments
are rows {1, 2}, {3, 4}, {5, 6}.

Demeaning within each worker gives $b$ and the columns of $A_r$ (all weights are 1):

| Obs | Worker | $b$ | F1 | F2 | Y1 | Y2 |
|---|---|---:|---:|---:|---:|---:|
| 1 | W1 | −0.45 | 0.5 | −0.5 | 0.5 | −0.5 |
| 2 | W1 | 0.45 | −0.5 | 0.5 | −0.5 | 0.5 |
| 3 | W2 | −0.55 | 0 | 0 | 0.5 | −0.5 |
| 4 | W2 | 0.55 | 0 | 0 | −0.5 | 0.5 |
| 5 | W3 | 0.25 | 0 | 0 | 0.5 | −0.5 |
| 6 | W3 | −0.25 | 0 | 0 | −0.5 | 0.5 |

and the reduced Gramian $S = A_r^\top A_r$:

$$
S = \begin{pmatrix}
 0.5 & -0.5 &  0.5 & -0.5 \\
-0.5 &  0.5 & -0.5 &  0.5 \\
 0.5 & -0.5 &  1.5 & -1.5 \\
-0.5 &  0.5 & -1.5 &  1.5
\end{pmatrix}
\quad (\text{rows and columns F1, F2, Y1, Y2}).
$$

## 2.4 What $S$ means

Read the firm columns of the table: they are zero on W2's and W3's rows. A stayer's firm
indicator is constant across their observations, so demeaning within the worker erases it. **Only
movers carry information about firms** once workers are eliminated: here, W1 alone. The
whole firm block of $S$,

$$
\begin{pmatrix} 0.5 & -0.5 \\ -0.5 & 0.5 \end{pmatrix},
$$

is a single edge between F1 and F2 of weight 0.5, and it is W1's move. A matrix of this shape is a
**graph Laplacian**: one vertex per level, each off-diagonal entry minus the weight of the edge
between its two vertices, each diagonal entry the total weight of its vertex's edges, so every row
sums to 0. Laplacians come back in every later chapter. This is the low-mobility
problem of chapter 1, now visible as one matrix entry: with few movers, the firm block of $S$ is
nearly disconnected, and that is what makes the reduced system hard.

Two consequences:

- **Absorbed columns.** If a firm had only stayers, its column of $A_r$ would be zero: the worker
  effects already explain it. `within` detects these columns ($S_{jj} = 0$), fixes their
  coefficient at $0$, and keeps LSMR off them.
- **The kernel moves to the kept terms.** $S$ has rank 2, with kernel spanned by $(1,1,0,0)$ and
  $(0,0,1,1)$: raising both firms (or both years) by a constant changes nothing, because the
  recovered worker effects absorb it. These are the full problem's two unidentified directions
  from chapter 1, seen on the kept terms.

## 2.5 Recovery and the demeaned response

Once LSMR returns $x$, the worker coefficients follow from 2.1, again one pass over the segments:

$$
x_e = G_{ee}^{+} A_e^\top \bigl(W^{1/2} y - A_k x\bigr).
$$

The demeaned response needs no extra work. The weighted residual of the full problem equals the
reduced residual ([A.3](../appendix_proofs.md#a3-the-reduced-system-loses-no-solution)),

$$
W^{1/2}\bigl(y - D\beta\bigr) = b - A_r x,
$$

so $\tilde y$ is $b - A_r x$ with $W^{1/2}$ undone. `within` reads it off the $b - A_r x$ that the
final audit measured (chapter 5) when the solve ended in a certified stop and no weight is zero.
Otherwise (no certified stop, or a zero weight, which cannot be undone) it computes
$y - D\beta$ row by row.

### In the example

Solving the reduced system gives one solution (any other differs by the kernel above):

| | F1 | F2 | Y1 | Y2 |
|---|---:|---:|---:|---:|
| $x$ | −0.30 | 0.30 | −0.15 | 0.15 |

Recovery gives the worker effects as the mean of $y_i - x_{F} - x_{Y}$ over each worker's rows:

| | W1 | W2 | W3 |
|---|---:|---:|---:|
| $x_e$ | 3.65 | 3.65 | 4.45 |

and the demeaned response is $b - A_r x$:

| Obs | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| $\tilde y$ | 0 | 0 | −0.4 | 0.4 | 0.4 | −0.4 |

$\tilde y$ sums to zero over every level of every term, as a demeaned response must. Raising both
firm effects by $c$ lowers every worker effect by $c$ (every observation has some firm) and leaves
$\tilde y$ unchanged.

## 2.6 Why only one term

Could the firms be eliminated next, the same way? Their block of $S$ above is not diagonal: once
workers are gone, two firms that share a worker are coupled. Eliminating firms now means solving
with that block: a graph Laplacian on the firms, which for a real panel is as hard as the
original problem. Elimination is exact and cheap only for a term whose block is diagonal, and
after one elimination, in general, no term's block is.

So the work divides cleanly. The largest term is solved exactly, once. The coupled remainder,
$S$, is solved iteratively, and chapter 3 is about making that iteration converge quickly.

---

## In the code

| Step | Where |
|---|---|
| Choosing $e$ and sorting rows into segments | `crates/within/src/design/incidence.rs`, `Incidence::new` |
| $G_{ee}^{+}$ | `crates/within/src/system.rs` (`eliminated_inverse`) |
| $P_e$ per segment | `crates/within/src/system/blocks.rs` |
| $A_r$ and $A_r^\top$ | `crates/within/src/system/operator.rs` |
| $\mathrm{diag}(S)$, absorbed columns | `crates/within/src/system.rs` (`Design::reduce`) |
| $b$, recovery of $x_e$, $\tilde y$ | `crates/within/src/system/response.rs` |

The reduced system replaced the full one in [#571](https://github.com/py-econometrics/within/issues/571),
after the A/B gate of [#564](https://github.com/py-econometrics/within/issues/564).
