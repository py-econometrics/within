# 6. What changes with varying slopes

[Overview](../0_overview.md) · [1 The problem](1_problem.md) · [2 Eliminating the largest term](2_elimination.md) · [3 Preconditioning](3_preconditioning.md) · [4 Local solves](4_local_solves.md) · [5 Stopping](5_stopping.md) · **6 Slopes** · [7 The coarse space](7_coarse_space.md) · [Proofs](../appendix_proofs.md)

Chapters 1–5 treat every term as a plain fixed effect: one coefficient per level. A **varying
slope** gives each level its own coefficient on a covariate as well: fixest's `firm[tenure]`, a
return to tenure that differs by firm. This chapter walks through what that changes, in the
order of chapters 1–5. The short version: one extra step at the start makes slopes look like
intercepts to everything after it, and the pair blocks keep factor width 2, with entries that are
no longer $\pm 1$. Everything new follows from that last fact.

Symbols follow the [glossary](../../GLOSSARY.md).

| Symbol | Meaning |
|---|---|
| $z$ | a slope covariate |
| channel | one coefficient column of a term: its intercept, or one slope |
| $u_q(i)$ | the orthogonalized loading of channel $q$ at observation $i$ |
| $R_t$, $\tilde D = DR$ | the orthogonalizing change of basis, the orthogonal design |
| $S_{gg}$ | a kept level's own block of $S$, its **level block** |
| $\Lambda$ | a dominance scaling |
| $\sigma$ | a signature |

---

## 6.1 Varying slopes

A term with slopes has several **channels**: its intercept and one per slope covariate. Row $i$
of its block of $D$ holds $1, z_1(i), z_2(i), \dots$ in the columns of its level $\ell_t(i)$. A
**DOF** is now a channel at a level, so a term with $L_t$ levels and $c_t$ channels has
$c_t L_t$ DOFs, and a DOF is no longer the same thing as a level.

### The extended example

The six observations of chapters 1–5, plus a third year for every worker (W1 stays at F2), with
**tenure at the current firm** as a covariate. The model gives each firm its own intercept and
its own return to tenure: `worker + year + firm[tenure]`.

| Obs | Worker | Firm | Year | Tenure $z$ | $y$ |
|---|---|---|---|---:|---:|
| 1 | W1 | F1 | Y1 | 0 | 3.2 |
| 2 | W1 | F2 | Y2 | 0 | 4.1 |
| 3 | W2 | F1 | Y1 | 0 | 2.8 |
| 4 | W2 | F1 | Y2 | 1 | 3.9 |
| 5 | W3 | F2 | Y1 | 0 | 5.0 |
| 6 | W3 | F2 | Y2 | 1 | 4.5 |
| 7 | W1 | F2 | Y3 | 1 | 4.4 |
| 8 | W2 | F1 | Y3 | 2 | 3.6 |
| 9 | W3 | F2 | Y3 | 2 | 5.2 |

Worker and year have 3 DOFs each; firm has 2 levels × 2 channels = 4. $m = 10$, and the design has
rank 7: three unidentified directions, and $9 - 7 = 2$ residual degrees of freedom.

Two of the three are chapter 1's shifts between intercepts. The third is new, and it is the
classic difficulty with returns to tenure: in this panel tenure is the year index (0, 1, 2) up to
one shift for F2 and one for W3, $z = \text{year} - [\text{F2}] + [\text{W3}]$. Raising both
firms' tenure slopes by $c$ can be undone by a linear year trend and those two shifts. The data
identify how the firms' returns to tenure **differ**, not their common level.

## 6.2 Orthogonalization: making slopes look like intercepts

Before anything else, `within` changes basis within every level of every term with slopes:

1. **Center** each slope on its weighted mean over the level's observations (when the term has an
   intercept).
2. **Orthonormalize** the centered slopes in the $W$-weighted inner product over the level's
   observations, by two passes of Cholesky QR.

The new loadings $u$ form the **orthogonal design** $\tilde D = DR$, with $R$ the change of basis
per level. Within each level, every channel is now orthogonal to every other, so a term's own
block of $G = \tilde D^\top W \tilde D$ is **diagonal** again: $w_\ell$ on the intercept, 1 on
each slope. That restores both facts chapter 1 built on: a term's own block is free to invert,
and all coupling sits between channels of *different* terms. It is why the subdomains of chapter
3 can be **channel pairs**: two channels of the same term never need to be solved together.

The fit is unchanged, since $W^{1/2}\tilde D$ spans the same space as $W^{1/2}D$, and the
coefficients are mapped
back once, at the end: $\beta = R\hat x$
([A.2](../appendix_proofs.md#a2-orthogonalization-changes-the-basis-not-the-fit)). If a level's slopes
are collinear with its intercept and each other (say every F1 observation had the same tenure),
the collinear direction becomes a zero column: a **dropped slope**, reported to the caller, with
coefficient 0.

### What it costs

Orthogonalization solves something exactly, but something small. It removes only the coupling
*inside* a level: between the level's intercept and its own slopes, a $c \times c$ matrix for a
term with $c$ channels (2 for `firm[tenure]`). Two levels of a term share no observation, so the
term's own block of $G$ is block diagonal, one such matrix per level, with nothing linking them.
"Exactly" means many independent $2 \times 2$ or $3 \times 3$ problems, not one large system.

The work is a few passes over the term's rows, each $O(n c^2)$: accumulating every level's
weighted slope means and its $c \times c$ Gram, and rewriting each row's loadings. On top of that
comes a $c \times c$ Cholesky per level, $O(L_t c^3)$ in all, a handful of operations per level
for $c = 2$. CholeskyQR2 does this twice, for accuracy. The total is comparable to a few LSMR
iterations, each of which also passes over every row.

What stays expensive is everything orthogonalization leaves alone: the coupling *between* terms,
a firm's tenure slope against the worker and year effects. Those are the cross blocks, and they
are what LSMR and the preconditioner of chapter 3 are for. Eliminating $e$ in chapter 2 is cheap
for the same reason: work confined to one term costs a pass over its rows plus independent work
per level.

### In the example

F1's tenures (observations 1, 3, 4, 8) are (0, 0, 1, 2), mean 0.75. Picture F1's intercept and
slope as a line over those four tenures. With raw tenure, changing the slope pivots the line at
tenure 0, so its average height over F1's observations moves too, and the intercept has to move
back: the two coefficients pull on the same thing. With centered tenure the line pivots at the
mean, and changing the slope leaves the average where it was.

That is all orthogonality means here: the centered tenures sum to zero over the level, so the
slope's column has no component along the intercept's. Scaling then gives the slope's column
length 1, which only sets its diagonal entry. F2's tenures (observations 2, 5, 6, 7, 9) are
(0, 0, 1, 1, 2), mean 0.8, and go the same way. All nine loadings:

| Obs | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $u$ | −0.452 | −0.478 | −0.452 | 0.151 | −0.478 | 0.120 | 0.120 | 0.754 | 0.717 |

In the firm term's own block of $G$, that interaction is the entry between a firm's intercept
and its own slope: $\sum z$ over the firm's observations, 3 for F1 and 4 for F2. After
orthogonalization it is 0, and the block looks like a plain term's:

![The firm term's block of G before and after orthogonalization](../images/orthogonalization_gram.svg)

## 6.3 Eliminating a term with slopes

The eliminated term $e$ is still the one with the most coefficients, channels counted: in the
example the **firm**, with 4 DOFs, not the worker. $P_e$ now projects onto all of $e$'s channels
in each segment, so $(I - P_e)$ **demeans and de-trends** within each firm: it removes each firm's
mean and its own tenure trend. Chapter 2 carries over unchanged; $G_{ee}$ is diagonal thanks to
6.2, and A.3–A.4 never assumed intercepts.

### In the example

The kept unknowns are W1, W2, W3, Y1, Y2, Y3 ($m_k = 6$); $S$ has rank 3, its kernel the three
unidentified directions of 6.1. The demeaned response, the same however it is computed, is

| Obs | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $\tilde y$ | 0 | −0.077 | −0.236 | 0.472 | 0.236 | −0.395 | 0.077 | −0.236 | 0.159 |

## 6.4 The level blocks of $S$

> **Status: level subdomains in the library (#665); level-block Jacobi a design.** Schwarz has the
> level subdomains below since #665. The diagonal rung still inverts $\mathrm{diag}(S)$. Chapter
> 7's coarse space runs on Schwarz with the level subdomains.

6.2 makes every level's channels orthogonal in $G$. Eliminating $e$ undoes that for the **kept**
terms. A kept level $g$'s own block of $S$ is

$$
S_{gg} = \Delta_g - \sum_{w} G_{gw}\, G_{ww}^{+}\, G_{wg},
$$

the sum running over the levels $w$ of $e$ that share observations with $g$. $\Delta_g$ is
diagonal by 6.2; the sum is not. 6.2 centred $g$'s slope over all of $g$'s observations. The
elimination centres it again, over each **spell**: the observations $g$ shares with one level of
$e$. Unless every spell sits at $g$'s mean of $z$, the two centrings disagree, and $g$'s intercept
and slope are correlated in $S$. With $e$ intercept-only, the entry is

$$
[S_{gg}]_{12} = -\sum_w \frac{m_{wg}}{n_w} \sum_{i \in w \cap g} u_g(i),
$$

with $m_{wg}$ the spell's observations and $n_w$ those of $w$ (weights 1). A slope on $e$ adds a
second sum of the same kind.

**Who is affected.** Only kept terms with slopes: an intercept-only kept term has $1 \times 1$
blocks. In the extended example the slope is on the eliminated term (the firms), so there is
nothing to do. In an AKM panel with worker and firm slopes the workers are eliminated and every
firm is affected.

**Why it matters.** The diagonal rung (3.2) inverts $\mathrm{diag}(S)$ and ignores the
off-diagonal entry. Scaled by its diagonal, the block is $\begin{pmatrix} 1 & \rho_g \\ \rho_g & 1 \end{pmatrix}$,
with $\rho_g$ the correlation of the level's intercept and slope after elimination, and its
condition number is $(1 + |\rho_g|)/(1 - |\rho_g|)$. Schwarz does not see it either: its
subdomains are pairs of channels of **different** terms (6.2), so none holds both channels of one
level.

**Level-block Jacobi.** The diagonal rung inverts each kept level's whole block instead of its
diagonal:

$$
M^{-1} = \mathrm{diag}_g\bigl(S_{gg}^{+}\bigr),
$$

one $c \times c$ block per kept level. For an intercept-only term the blocks are $1 \times 1$ and
this is the diagonal rung as it is. The pseudo-inverse extends the diagonal's rule for absorbed
columns (chapter 2): a channel that $e$ explains completely once the level's other channels are
accounted for is a kernel direction of $S_{gg}$, and its coefficient stays 0.

It is the same as orthogonalizing each level's channels once more, now in $S$: any $T_g$ with
$T_g^\top S_{gg} T_g = I$, Gram–Schmidt for one, gives the same iterates as a change of basis
([A.13](../appendix_proofs.md#a13-a-change-of-basis-is-a-preconditioner)), because
$T_g T_g^\top = S_{gg}^{-1}$. The preconditioner form needs no such basis: the products with $A_r$,
the back-transform and the implicit intercept column stay as they are.

**Level subdomains.** Schwarz keeps its channel pairs, which 6.2's orthogonality in $G$ makes
possible, and gets one more subdomain per kept level with slopes: all of the level's channels, with
$S_{gg}$ as its local operator, solved exactly. A DOF in $c_j$ channel pairs and one level
subdomain counts $c_j + 1$ subdomains in the partition of unity (3.6), so its weights become
$1/\sqrt{c_j + 1}$, and A.6 still makes $M^{-1}$ symmetric positive semidefinite. Intercept-only
terms get no level subdomain: their $1 \times 1$ blocks are the diagonal of $S$, which their pairs
with $e$ already hold, exactly when $e$ is intercept-only
([A.5](../appendix_proofs.md#a5-a-pair-with-the-eliminated-term-gives-ss-diagonal-block)) and
one share per channel of $e$ otherwise (6.5).

**What it costs.** Forming every $S_{gg}$ is one pass over the rows, like $\mathrm{diag}(S)$ with
$c \times c$ values per level instead of $c$, plus a $c \times c$ pseudo-inverse per level. Each
application adds a $c \times c$ product per level, $O(L c^2)$ against the $O(n)$ pass over the rows
that every iteration makes anyway.

### In the example

The extended example has nothing to do here, so take a smaller panel: five workers, two firms, and
`worker + firm[t]`. Workers have 5 DOFs and firms 4, so the workers are eliminated and the firms'
slopes are kept.

| Worker | Spell at F1 ($t$) | Spell at F2 ($t$) |
|---|---|---|
| A | 1, 2 | 3, 4 |
| B | 3, 4 | |
| C | | 1, 2 |
| D | 2, 3 | |
| E | | 2, 3 |

Both firms have mean $t = 2.5$ and centred squared length 5.5, so $u = (t - 2.5)/\sqrt{5.5}$, and
6.2 gives F1 the block $\mathrm{diag}(6, 1)$ of $G$. After eliminating the workers:

$$
S_{F1,F1} = \begin{pmatrix} 1 & -1/\sqrt{5.5} \\ -1/\sqrt{5.5} & 5/11 \end{pmatrix}
\approx \begin{pmatrix} 1 & -0.426 \\ -0.426 & 0.455 \end{pmatrix}.
$$

The off-diagonal entry is the spells': A was at F1 early ($\sum u = -2/\sqrt{5.5}$, weighted
$m/n = 2/4$), B late ($+2/\sqrt{5.5}$, weight $2/2$), D at F1's mean (sum 0), so
$[S]_{12} = \tfrac{2}{4}\cdot\tfrac{2}{\sqrt{5.5}} - \tfrac{2}{2}\cdot\tfrac{2}{\sqrt{5.5}} = -1/\sqrt{5.5}$.
Its correlation is $\rho = -\sqrt{2/5} \approx -0.63$: the diagonal, which applies
$\mathrm{diag}(1, 11/5)$, sees F1 with condition number 4.44. Level-block Jacobi applies the block's
inverse, with determinant $5/11 - 2/11 = 3/11$:

$$
S_{F1,F1}^{-1} = \frac{11}{3}\begin{pmatrix} 5/11 & 1/\sqrt{5.5} \\ 1/\sqrt{5.5} & 1 \end{pmatrix}
\approx \begin{pmatrix} 1.667 & 1.563 \\ 1.563 & 3.667 \end{pmatrix},
$$

and sees F1 with condition number 1.

F2 is the mirror image: C early, A late, E at the mean.

## 6.5 Pair blocks: still width 2, no longer $\pm 1$

A channel pair's factor still has one column per observation and two nonzeros per column, but the
nonzeros are the loadings:

$$
\text{column } i = \sqrt{w_i}\,\bigl(u_q(i)\, e_{\ell_q(i)} + u_r(i)\, e_{\ell_r(i)}\bigr).
$$

For two intercepts both loadings are 1 and chapter 4 applies as it stands. With a slope, a
loading can have either sign, so a cross block can hold entries of both signs, and a pair block
is no longer a Laplacian after one fixed switching.

The two kinds of local operator from chapter 3 remain. A pair of $e$'s channel $c$ with a kept
channel $q$ becomes the complement onto $q$; with slopes, $e$ has several channels and each pair
sees only its own: $\Delta_q$ less **$c$'s share** of $e$'s Schur term. $S$'s diagonal block
subtracts all the shares together, so a complement is no longer $S$'s block exactly
([A.5](../appendix_proofs.md#a5-a-pair-with-the-eliminated-term-gives-ss-diagonal-block), remark).

### In the example

Five channel pairs: (F, W), (F[z], W), (F, Y), (F[z], Y) are complements onto W or Y; (W, Y) is a
kept pair of two intercepts. Onto the workers:

$$
\underbrace{\begin{pmatrix} 1.95 & -0.75 & -1.2 \\ -0.75 & 0.75 & 0 \\ -1.2 & 0 & 1.2 \end{pmatrix}}_{(F,\,W)}
\qquad
\underbrace{\begin{pmatrix} 2.667 & 0.205 & 0.129 \\ 0.205 & 2.795 & 0 \\ 0.129 & 0 & 2.871 \end{pmatrix}}_{(F[z],\,W)}
$$

The first is a Laplacian, rows summing to 0, like chapter 4's. The second has **positive**
off-diagonal entries and rows with room to spare. Each subtracts its channel's share from
$\Delta_W = \mathrm{diag}(3, 3, 3)$; $S$'s worker block subtracts both (its W1 entry is
$3 - 1.05 - 0.333 = 1.617$).

## 6.6 Width 2 means a dominance scaling exists

Chapter 4's solvers need a diagonally dominant matrix with nonpositive off-diagonal entries. A
signed pair block is neither, but it is close: a symmetric matrix has factor width at most 2 if
and only if some positive diagonal $\Lambda$ makes $\Lambda G_{qr} \Lambda$ weakly **diagonally
dominant**, every diagonal entry at least the sum of its row's off-diagonal magnitudes (Boman,
Chen, Parekh and Toledo, 2005). Every pair block and every complement has factor width at most 2
([A.11](../appendix_proofs.md#a11-signed-pair-blocks-scale-switch-or-cover-exactly)), so a
**dominance scaling** always exists. Solving with the scaled block is as good as solving with the
original: $G_{qr}x = v$ exactly when $(\Lambda G_{qr} \Lambda)\,\tilde x = \Lambda v$ and
$x = \Lambda \tilde x$.

approx-chol computes one per component, iteratively, and **certifies** it when dominance holds
within a relative slack (`tolerance`, default $10^{-9}$, within `max_iterations`, default 2048).
A component whose scaling is not certified in that budget is **unscalable**: its diagonal is
lifted just enough to make it dominant (a **clamp**), which changes the local operator and costs
iterations, never correctness, and the build records a warning (`on_failure = Warn`, the default)
or fails (`Error`). Unscalable means the iteration did not get there, not that no scaling exists.

In the example both slope complements are dominant as they stand: their surplus rows need no
scaling.

## 6.7 Signs: switching, or the Gremban cover

A dominant component with mixed signs can still be turned into chapter 4's form if it is
**balanced**: some signature $\sigma$ (a sign per DOF) makes every off-diagonal entry of
$\sigma \Lambda G \Lambda \sigma$ nonpositive. Equivalently, every cycle of its graph has an even
number of positive entries. Plain pairs are always balanced (chapter 4's switching is
$\sigma = (+1, -1)$); slope pairs generically are not.

- **Balanced:** switch, and the component is an SDDM matrix (a Laplacian plus a nonnegative
  diagonal): chapter 4 applies unchanged.
- **Frustrated** (not balanced): no switching works. A component with at most `dense_threshold`
  levels on its kept side (24) is factored as it is, signed, by dense elimination. A larger one
  goes through its **Gremban cover**, a Laplacian-type system of twice the size whose solution
  gives the component's exactly
  ([A.11](../appendix_proofs.md#a11-signed-pair-blocks-scale-switch-or-cover-exactly)). The
  cover is approx-chol's default route (`FrustratedRoute::Cover`); it also offers signed
  elimination on the block itself.

### In the example

$(F[z], W)$'s graph is a path (W2–W1–W3: W2 and W3 share no firm), so it has no cycle and is
balanced: $\sigma = (+1, -1, -1)$ on W1, W2, W3 makes both positive entries negative. $(F[z], Y)$,

$$
\begin{pmatrix} 1.953 & -0.035 & 1.082 \\ -0.035 & 2.849 & 0.186 \\ 1.082 & 0.186 & 1.732 \end{pmatrix}
\quad (\text{Y1, Y2, Y3}),
$$

is a triangle with entries $-0.035$, $+1.082$ and $+0.186$: two positive, an even number, so it is
balanced too. Had the tenures made one or three of them positive, it would be
frustrated and go through the cover.

## 6.8 Floating or grounded

Chapter 4's components were all **floating**: rows summing to exactly 0, a null vector, and a
local solve that keeps it. A component whose scaled rows have room to spare (a positive surplus
somewhere) is **grounded**: nonsingular, with no kernel. Slope pairs are usually grounded; in the
example, $(F[z], W)$ and $(F[z], Y)$ are, while $(F, W)$, $(F, Y)$ and $(W, Y)$ float. A
frustrated component is always nonsingular, even with no surplus: a connected signed graph has a
singular Laplacian only when it is balanced (Zaslavsky, 1982;
[A.11](../appendix_proofs.md#a11-signed-pair-blocks-scale-switch-or-cover-exactly), remark).

This matters for chapter 5's kernel rule: grounded local solves add nothing to $\ker M^{-1}$, and
with slopes, as without, the kernel the floating ones add stays inside $\ker A_r$
([A.9](../appendix_proofs.md#a9-the-kernel-rule), part 3). Whether a component floats is decided
from its scaled rows, within a rounding band; a grounded component inside that band, treated as
floating, is one way a local solve gets a kernel its operator lacks (chapter 5, 5.5).

---

## In the code

| Step | Where |
|---|---|
| Channels, slopes per term | `crates/within/src/design/channel.rs`, `design/effect.rs` |
| Orthogonalization: level moments, CholeskyQR2, dropped slopes, back-transform | `crates/within/src/system/basis.rs`, `system/basis/level_moments.rs` |
| Level blocks, level subdomains | `crates/within/src/system/blocks.rs`, `crates/within/src/precond/schwarz.rs` |
| Level-block Jacobi (design) | not in the library; the prototype: `node_blocks`, `OneLevel::levels`, `OneLevel::apply` in `prototypes/patch-coarse/src/bin/generic.rs` on `proto/patch-coarse-space` |
| Scaling settings (`tolerance`, `max_iterations`, `on_failure`) | `crates/within/src/config.rs` (`ScalingConfig`) |
| Dominance scaling, balance, clamp | approx-chol 0.8.2 `src/sgdd/scaling.rs`, `sgdd/reduction.rs` |
| Gremban cover, signed elimination | approx-chol `src/factor/sdd.rs`, `factor/sign.rs`, `factor/config.rs` (`FrustratedRoute`) |

## References

**Boman, E. G., Chen, D., Parekh, O. & Toledo, S.** (2005). *On factor width and symmetric
H-matrices*. Linear Algebra and its Applications, 405, 239–248. doi:10.1016/j.laa.2005.03.029.

**Gremban, K. D.** (1996). *Combinatorial Preconditioners for Sparse, Symmetric, Diagonally
Dominant Linear Systems*. PhD thesis, Carnegie Mellon University.

**Zaslavsky, T.** (1982). *Signed graphs*. Discrete Applied Mathematics, 4(1), 47–74.
