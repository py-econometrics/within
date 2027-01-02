# 6. What changes with varying slopes

[Overview](../0_overview.md) · [1 The problem](1_problem.md) · [2 Eliminating the largest term](2_elimination.md) · [3 Preconditioning](3_preconditioning.md) · [4 Local solves](4_local_solves.md) · [5 Stopping](5_stopping.md) · **6 Slopes** · [Proofs](../appendix_proofs.md)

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

## 6.4 Pair blocks: still width 2, no longer $\pm 1$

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

## 6.5 Width 2 means a dominance scaling exists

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
within a relative tolerance (`tolerance`, default $3 \cdot 10^{-5}$, within `max_iterations`, default 256).
A component whose scaling is not certified in that budget is **unscalable**: its diagonal is
lifted just enough to make it dominant (a **clamp**), which changes the local operator and costs
iterations, never correctness, and the build records a warning (`on_failure = Warn`, the default)
or fails (`Error`). Unscalable means the iteration did not get there, not that no scaling exists.

In the example both slope complements are dominant as they stand: their surplus rows need no
scaling.

## 6.6 Signs: switching, or the Gremban cover

A dominant component with mixed signs can still be turned into chapter 4's form if it is
**balanced**: some signature $\sigma$ (a sign per DOF) makes every off-diagonal entry of
$\sigma \Lambda G \Lambda \sigma$ nonpositive. Equivalently, every cycle of its graph has an even
number of positive entries. Plain pairs are always balanced (chapter 4's switching is
$\sigma = (+1, -1)$); slope pairs generically are not.

- **Balanced:** switch, and the component is an SDDM matrix (a Laplacian plus a nonnegative
  diagonal): chapter 4 applies unchanged.
- **Frustrated** (not balanced): no switching works. A component with at most `dense_threshold`
  levels on its kept side (24) is factored as it is, signed, by dense elimination. A larger one
  goes through its **Gremban cover**, a Laplacian-type system on two copies of each level whose
  solution gives the component's exactly
  ([A.11](../appendix_proofs.md#a11-signed-pair-blocks-scale-switch-or-cover-exactly)). One
  side of the cover is then eliminated as chapter 4 eliminates a plain pair's, leaving two copies
  of the kept side to factor. With the complement formed exactly this is the same as covering the
  exact complement, and the cover adds no error. Sampled (the default), each eliminated level's
  star is drawn once on each sheet, its neighbours placed on the sheet their sign says, so the
  two sheets no longer mirror each other and the sampled system is unbiased rather than exact. The
  eliminated side's own factor, $D_e^{-1}C$, is kept once, signed: the cover never doubles it. The
  cover is the route `within` names in approx-chol's config (`FrustratedRoute::Cover(Auto)`);
  approx-chol also offers signed elimination on one sheet.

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

## 6.7 Floating or grounded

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
from its scaled rows, within a rounding band where an observation that grounds it, such as one with
slope 0, still counts; a grounded component inside that band, treated as floating, is one way a
local solve gets a kernel its operator lacks (chapter 5, 5.5).

## 6.8 A covariate two terms share

In `worker[year] + firm[year]`, raising every worker's trend by $c$ and lowering every firm's by $c$ changes
no fitted value. That shift is harmless; its slow variants cost iterations. Where workers move only
between similar firms, a shift that varies gradually along the firms hardly changes the fit either. No pair
block sees it: centering the year per level (6.2) spreads it over intercepts and slopes.

So a covariate two terms share gets **one more subdomain**, on both terms' kept unknowns. Shared means that
the slopes of each term fit it up to 1/32 of its energy, not that two slopes match: a year is a worker's
experience up to an intercept, and slopes on $a$ and $b$ hold one on $a + b$. Every covariate of the two terms
is tried, less what the ones found before it hold.

The subdomain's operator $H$ couples the two terms over $z_q$, $z_r$, each term's fit of the covariate $z$,
scaled to unit norm, and centered once if both have an intercept: factor width 2 again, and for equal ones a
graph Laplacian up to signs, with the shift as its null vector. $T$ writes a slope on $z$ in the solve
coordinates, and the local solve is $T B T^\top$, $B \approx H^{+}$. As $T d$ fits what $d$ does over $z$,
$T^\top S T \preceq H$ up to rounding: solved exactly, no correction overshoots. It is only there for speed, and
left out where its scaling fails (6.5).

## 6.9 Weights where the overlap is uneven

No pair holds two channels of one level, so where kept terms have several, one more subdomain holds these
terms' level blocks of $S$, each inverted on its own but where levels are linked (6.10). Levels of a term of one
channel are in it only where they are linked, be it that $e$ alone has several.

A kept DOF then lies in one subdomain for each channel of the other terms, in the level blocks if its own term
has several channels, and in one for each covariate its term shares with each other term. In `worker + firm[a, b] + year`, workers
eliminated, a firm's unknowns lie in 3 subdomains each and a year's in 4. The weights (3.6) have two rules to
meet:

- **On every kept DOF they add up to 1**, absorbed ones aside, which stay 0, and terms of one channel with levels
  in a set (6.10), where the sum can be less. Else the corrections of some terms are too large next to those of
  others. With exact local solves and no shared covariate, the least nonzero eigenvalue of $M^{-1}S$ is then at
  least half that of $\Delta^{+}S$, $\Delta$ the diagonal of $G$, less the factor A.6's part 4 gives with groups.
- **Each subdomain has one.** Weights that differ inside a pair, as $1/\sqrt{c}$ on DOFs in $c$ subdomains,
  distort its correction. Where few rows tell the pair's two terms apart, raising one and lowering the other
  hardly changes the fit, so the local solve returns large multiples of that shift. Unevenly weighted, it is no
  such shift any more, and unless $e$ absorbs it, it overshoots without bound. With one weight each, exact solves of pairs and shared
  covariates add at most the sum of their weights to the largest eigenvalue of $M^{-1}S$.

Many weights meet both. `within` takes the **max-min fair** ones: the least weight is as large as it can be, then
the next. The least one matters, as a subdomain's slow directions are corrected in proportion to its weight. All
weights rise together until some DOF's add up to 1; its subdomains keep theirs, and the others rise on. In the
example the pairs of a firm channel with the years stop at $1/4$, as does the years' pair with the workers. The
level blocks and the pairs of a firm channel with the workers share what is left, $3/8$ each. Where every
DOF lies in $c$ subdomains, all weights are $1/c$
([A.6](../appendix_proofs.md#a6-the-partition-of-unity-and-the-additive-schwarz-operator)).

## 6.10 Levels solved together

The pairs see each channel apart, and a level block sees each level apart. Neither sees a direction in which
channels of several levels cancel: intercepts and slopes of a few linked levels that hardly change the fit
together. $M^{-1}$ corrects it by a small part each time, and such directions grow in number with the panel. So
`within` joins the levels concerned and inverts $S$ on what it joins.

Take disjoint blocks $g, h$ of levels and $W_g$ with $W_g S_{gg} W_g^\top = I$. The blocks' inverses leave $S$ on
the two the eigenvalues $1 \pm \rho$, $\rho$ the canonical correlations of the two given $e$: the singular values
of $K_{gh} = W_g S_{gh} W_h^\top$. So they are far from solving the two where $\rho$ is large, and

$$\kappa_{gh} = \|K_{gh}\|_F \ge \rho_{\max}$$

is how strongly the blocks are linked, the block form of the strength of connection of algebraic multigrid.
Every level starts as a block. Two rounds of one step follow: join the blocks with $\kappa \ge 0.3$, the strongest
first, up to a size (single-linkage clustering), and solve $S$ on what is joined.

1. **Levels**, up to `max_linked` / 8 of them (8 by default). They are joined whole and are one block from then on,
   with a $W_g$ of its own.
2. **What is left between the blocks.** The size cuts strong links, and a block's own slow directions can be linked
   where none of its levels is. Now only the directions in which blocks are linked are joined. $W_g$ is free up to a
   rotation, so each block's is turned until its first rows span these directions: Gram–Schmidt on the columns of all
   its $K_{gh}$, the longest first, until less than 0.3 of them together is left. A set joins these first rows of
   several blocks, at most `max_linked` (64 by default, configurable).

So with $W$ the blocks' $W_g$, and $T$ the inverse of $W S W^\top$ on each set and $I$ on the rows in none, the level
subdomain applies

$$W^\top T\, W.$$

Without sets that is $S$'s inverse on each block; with them it is $S^{-1}$ but for the weak correlations and what the
size still cuts. It is positive semidefinite whatever is joined. Where $S$ is singular on a block or a set, or
rounding, $W$ or $T$ leaves a part out, as for a level alone. It stays one subdomain with one weight: the sets as a
subdomain of their own, added on top, would raise the largest eigenvalue of $M^{-1}S$.

**Why exact blocks.** $S$ is a graph, its nodes the levels and its edges small matrices, so one would leave out the
weak edges and factor the rest (a sparse Cholesky). That took fewer iterations on many panels, about half on some, but
it is not safe: a slow direction is one in which the entries of $S$ all but cancel, and without the small ones the
matrix can be indefinite there. Four panels took 1.2 to 2.6 times the iterations. Adding what is left out to the
diagonal, or leaving it out at random without bias, was worse on most. A set has all of $S$'s entries on its rows.

**Why two rounds, and the first whole.** A third round helped few panels and cost much setup, as it reads the rows of
ever larger blocks again. With only the linked directions in the first round too, several panels no longer converged.

**How large a set may be.** `max_linked` weighs iterations against setup and memory. It matters most with several
slopes per term: at 1M rows and three slopes `t3_akm` took 491 iterations with 32, 236 with 64, 92 with 128, the
fastest, and 103 with 256, the slowest. With one slope 64 was faster than 128. `max_linked = 0` leaves each level to
itself.

**How much memory.** What is stored is bounded whatever the links: with $w$ channels per term, a
joined block has at most $w$ `max_linked` / 8 coordinates, and each of its unknowns is in one row of $W$, of that
length, and in one of $T$, of that length or up to `max_linked`. By default and with one slope that is up to 640 bytes
per unknown. A block can have hundreds of links, so the search keeps only their
strengths: each block looks at all of its own once, picks its directions from them and drops them. Beside
that, each thread holds the coupling of the block it is at to every level it meets.

**What the search costs at most.** With a given `max_linked` its time is $O(n \log n)$ in the rows $n$, and its memory
linear in them and in the unknowns, whatever the design. Three bounds give this.

- *Rows read.* A level $l$ of $e$ is read only from blocks with one of at most 16 levels on it. So a round reads at
  most $16 n$ rows, for a fixed cost each. So does building the sets, as they share no unknown. Sorting adds the
  $\log n$.
- *Links.* Let $S = \sum_l G_l^\top G_l$ over the levels of $e$, $V_h$ the $G_l W_h^\top$ of a block $h$ one below the other, and
  $U_b$ the same for a block $b$ that looks, with 0 for each $l$ it does not read. Then $K_{bh} = U_b^\top V_h$ and
  $U_b^\top U_b \preceq W_b S_{bb} W_b^\top = I$. For each $l$ at most 16 of the $U_b$ are not 0, so
  $\|\sum_b U_b x_b\|^2 \le 16 \sum_b \|x_b\|^2$ for any $x$, and $\sum_b \kappa_{bh}^2 \le 16 \|V_h\|_F^2$, which is at most 16 for each
  coordinate of $h$. With $\kappa \ge 0.3$ that is at most 178 links per unknown.
- *One block.* A block that would read more than 65,536 rows does not look. So a thread meets at most that many
  levels per term at once: with two kept terms and one slope, 34 MB. By the first bound at most one block per 4,096
  rows is left out so, and only for links to these is $K$ kept.

The iterations have no such bound.

**What the constants are for.** The threshold and the sizes are the method. They are measured, not derived, and
many weak links that add up are not seen. Two more bound the search's work. A level of $e$ with more than 16 levels
on it is left out: it couples each two of them by about one over their number. Levels of one channel do not count
where the search starts from one of several channels, so a worker with 20 years still links its firms. And a block that
would read more than 65,536 rows does not look for links itself: the others find it, but a link of two such is not
seen, nor one with a level of one channel over levels of $e$ that are left out for that level. The search runs beside
the factorization of the pairs.

---

## In the code

| Step | Where |
|---|---|
| Channels, slopes per term | `crates/within/src/design/channel.rs`, `design/effect.rs` |
| Orthogonalization: level moments, CholeskyQR2, dropped slopes, back-transform | `crates/within/src/system/basis.rs`, `system/basis/level_moments.rs` |
| Scaling settings (`tolerance`, `max_iterations`, `on_failure`) | `crates/within/src/config.rs` (`ScalingConfig`) |
| Dominance scaling, balance, clamp | approx-chol `src/sgdd/scaling.rs`, `sgdd/reduction.rs` |
| Levels solved together: the two rounds, the blocks, the search and its limits; solving them | `crates/within/src/system/level_groups.rs`, `level_groups/blocks.rs`, `level_groups/links.rs`; `precond/schwarz.rs` |
| The route a frustrated component takes | `crates/within/src/precond/schwarz/pairs.rs` (`factor_config`) |
| The weights | `crates/schwarz-precond/src/overlap.rs` (`fair_weights`) |
| A shared covariate's subdomain: finding it, solving it | `crates/within/src/system/shared.rs`, `precond/schwarz/shared.rs` |
| Gremban cover, signed elimination | approx-chol `src/factor/sdd.rs`, `factor/sign.rs`, `factor/config.rs` (`FrustratedRoute`) |

## References

**Bertsekas, D. & Gallager, R.** (1992). *Data Networks*, 2nd ed. Prentice Hall. Section 6.5.2: max-min
fairness, and the weights that rise together.

**Boman, E. G., Chen, D., Parekh, O. & Toledo, S.** (2005). *On factor width and symmetric
H-matrices*. Linear Algebra and its Applications, 405, 239–248. doi:10.1016/j.laa.2005.03.029.

**Gremban, K. D.** (1996). *Combinatorial Preconditioners for Sparse, Symmetric, Diagonally
Dominant Linear Systems*. PhD thesis, Carnegie Mellon University.

**Zaslavsky, T.** (1982). *Signed graphs*. Discrete Applied Mathematics, 4(1), 47–74.
