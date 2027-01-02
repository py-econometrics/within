# Appendix: Proofs

Each proposition here is stated in a chapter and proved once, here. Each names the code that relies
on it: when that code changes, recheck the proof. Results from the literature are cited where they
are used, not proved again. Symbols follow the [glossary](../GLOSSARY.md).

---

## A.1 The normal equations and their solutions

**Setting.** $A = W^{1/2}D$, $G = A^\top A$, an intercept-only design with $T$ terms.

**Proposition.**
1. The normal equations $G\beta = A^\top W^{1/2}y$ always have a solution.
2. All solutions give the same fit $(D\beta)_i$ on every observation with $w_i > 0$, hence the
   same demeaned response there.
3. Their differences form $\ker G = \lbrace z : (Dz)_i = 0 \text{ for every } i \text{ with } w_i > 0 \rbrace$.
   With two terms, $\dim \ker G$ is the number of connected components of the interaction graph.
   With $T \ge 3$, a component in which $p$ terms take part contributes at least $p - 1$
   dimensions, and can contribute more.

**Proof.**
1. $A^\top W^{1/2} y \in \mathrm{range}\, A^\top = \mathrm{range}\, A^\top A$.
2. Two solutions differ by some $z$ with $Gz = 0$, so $\lVert Az \rVert^2 = z^\top G z = 0$:
   $W^{1/2} D z = 0$, i.e. $(Dz)_i = 0$ wherever $w_i > 0$.
3. The description of $\ker G$ is step 2 read backwards. $(Dz)_i = \sum_t z_{t,\ell_t(i)}$, so
   $z \in \ker G$ means every observation with $w_i > 0$ sums its levels' entries to 0. A level
   with no such observation is a component of its own, and its entry is free.
   *Two terms:* each edge $(j, k)$ forces $z_{1,j} = -z_{2,k}$; along a path, term 1's entries on
   the component are one constant $c$ and term 2's are $-c$: one dimension per component.
   *$T \ge 3$:* on a component, let $\mathbf 1_t$ be the indicator of term $t$'s levels in it,
   and fix a term $t_0$ that takes part. Every observation of the component has exactly one level
   of each participating term, so $\mathbf 1_t - \mathbf 1_{t_0} \in \ker G$ for each other
   participating $t$: $p - 1$ independent vectors. Chapter 1's example with W1 staying at F1 is
   connected, has $p = 3$, and has a kernel of dimension 3. ∎

**Relied on by.** No code computes the kernel; the correctness criterion "correct mod
identification" (chapter 1, chapter 5) rests on 1 and 2.

---

## A.2 Orthogonalization changes the basis, not the fit

**Setting.** For each level $\ell$ of a term with slopes, $X_\ell$ holds the level's rows of that
term's channels (intercept first). Orthogonalization centers the slopes on their weighted level
mean and orthonormalizes them in the $W$-weighted inner product, giving $\tilde X_\ell = X_\ell R_\ell$
with $R_\ell$ upper triangular once the slopes are put in the order they are picked, the one with
the largest share of its centered $W$-norm left first; a slope linearly dependent on the intercept
and the slopes picked before it becomes a zero column. $R$ is block diagonal over (term, level),
and $\tilde D = DR$.

**Proposition.**
1. $\mathrm{range}\, W^{1/2}\tilde D = \mathrm{range}\, W^{1/2}D$, so both designs give the same
   fit on every observation with $w_i > 0$, and the same demeaned response there. (Without the
   weights this can fail: a slope that is collinear only on the weighted rows is dropped.)
2. If $\hat x$ is a weighted least-squares solution for $\tilde D$, then $\beta = R\hat x$ is one
   for $D$, with $D\beta = \tilde D\hat x$.
3. Within each level, $\tilde X_\ell^\top W \tilde X_\ell$ is diagonal: $w_\ell$ on the intercept, 1
   on each kept slope, 0 on each dropped one. Hence each term's block of
   $\tilde D^\top W \tilde D$ is diagonal.

**Proof.**
1. Centering subtracts a multiple of the intercept column from a slope column, and
   orthonormalization in the $W$ inner product is a QR factorization of $W^{1/2}$ times the
   centered columns, with the rank-deficient directions zeroed: it replaces them by a basis of the
   span of $W^{1/2}$ times them. So $\mathrm{span}\, W^{1/2}\tilde X_\ell = \mathrm{span}\, W^{1/2}X_\ell$
   for every level. $W^{1/2}D$'s range is the sum, over terms and levels, of these spans placed on
   the level's rows; the same holds for $W^{1/2}\tilde D$.
2. $\tilde D \hat x = D R \hat x = D\beta$, and by 1 the weighted least-squares fit onto the
   common range of $W^{1/2}\tilde D$ and $W^{1/2}D$ is the same.
3. The centered slopes are $W$-orthogonal to the intercept (their weighted mean is 0), and
   orthonormal to each other by construction; the intercept's own entry is
   $\sum_{i \in \ell} w_i = w_\ell$. Two levels of a term share no row, so cross-level entries are
   0. ∎

**Relied on by.** `crates/within/src/system/basis.rs` (`OrthogonalSlopes`, its back-transform) and
`system/basis/level_moments.rs`.

---

## A.3 The reduced system loses no solution

**Setting.** $A = [A_e \; A_k]$, $G_{ee} = A_e^\top A_e$, $P_e = A_e G_{ee}^{+} A_e^\top$,
$A_r = (I - P_e)A_k$, $b = (I - P_e)W^{1/2}y$, and for any $x$

$$
x_e(x) = G_{ee}^{+} A_e^\top \bigl(W^{1/2}y - A_k x\bigr).
$$

**Proposition.** The kept parts $x$ of the solutions $(x_e, x)$ of the full normal equations
$A^\top(W^{1/2}y - A_e x_e - A_k x) = 0$ are exactly the solutions of the reduced normal equations
$A_r^\top(b - A_r x) = 0$. For such an $x$, $(x_e(x), x)$ is a full solution, and its residual is

$$
W^{1/2}y - A_e\, x_e(x) - A_k x = b - A_r x .
$$

**Proof.** $P_e = A_e A_e^{+}$ is the orthogonal projection onto $\mathrm{range}\, A_e$:
symmetric, idempotent, and $A_e^\top P_e = A_e^\top$. Write $v = W^{1/2}y - A_k x$.

*Residual identity.* $A_e x_e(x) = P_e v$, so the full residual is
$v - P_e v = (I - P_e)v = b - A_r x$.

*Reduced ⇒ full.* Let $A_r^\top(b - A_r x) = 0$ and $r = (I - P_e)v$. Then
$A_e^\top r = (A_e^\top - A_e^\top P_e)v = 0$, and, $I - P_e$ being a symmetric idempotent,
$A_k^\top r = A_k^\top (I - P_e)(I - P_e) v = A_r^\top (b - A_r x) = 0$. So $A^\top r = 0$.

*Full ⇒ reduced.* Let $(x_e, x)$ solve the full equations, with residual
$r = v - A_e x_e$. From $A_e^\top r = 0$, $r \perp \mathrm{range}\, A_e$, so
$r = (I - P_e) r = (I - P_e) v = b - A_r x$, since $(I - P_e)A_e = 0$. Then
$A_r^\top(b - A_r x) = A_k^\top (I - P_e) r = A_k^\top r = 0$. ∎

**Consequence.** The fit $D\beta$, and so $\tilde y$, is the same whichever reduced solution
LSMR returns, and $\tilde y = W^{-1/2}(b - A_r x)$ wherever $w_i > 0$.

**Relied on by.** `crates/within/src/system/response.rs`: `reduce` forms $b$,
`recover` forms $x_e$, `fit` reads $\tilde y$ off the measured $b - A_r x$.

---

## A.4 The reduced Gramian is the Schur complement

**Proposition.** $S = A_r^\top A_r = G_{kk} - G_{ke}\, G_{ee}^{+}\, G_{ek}$.

**Proof.** With $I - P_e$ symmetric and idempotent,

$$
A_r^\top A_r = A_k^\top (I - P_e) A_k
= A_k^\top A_k - A_k^\top A_e\, G_{ee}^{+}\, A_e^\top A_k
= G_{kk} - G_{ke}\, G_{ee}^{+}\, G_{ek}. \qquad ∎
$$

**Consequences.** $S$ is symmetric positive semidefinite. Its diagonal entry
$S_{jj} = \lVert (I - P_e) a_j \rVert^2$ is zero exactly when column $a_j$ of $A_k$ lies in the span
of $A_e$: the **absorbed** columns. Since $G_{ee}$ is diagonal, $S$'s entries are read from $G$
without forming $S$, which is how the preconditioners of chapter 3 build on it.

**Relied on by.** `crates/within/src/system.rs` ($\mathrm{diag}(S)$, the absorbed columns),
`crates/within/src/system/level_blocks.rs` (the level blocks), `crates/within/src/system/operator.rs` (holding $x$ at 0 on the absorbed
columns) and `crates/within/src/precond/schwarz/pairs.rs` ($G$'s pair factors).

---

## A.5 A pair with the eliminated term gives S's diagonal block

**Setting.** An intercept-only design; $e$ the eliminated term, $q$ a kept term. The pair block of
$(e, q)$ is $\begin{pmatrix} \Delta_e & C_{eq} \\ C_{qe} & \Delta_q \end{pmatrix}$, and its
complement onto $q$ is $\Delta_q - C_{qe}\,\Delta_e^{+}\,C_{eq}$.

**Proposition.** The complement onto $q$ equals $S_{qq}$, the diagonal block of
$S = A_r^\top A_r$ on $q$'s DOFs. It is a graph Laplacian on $q$'s levels: its off-diagonal
entries are $\le 0$ and its rows sum to 0.

**Proof.** By A.4, $S = G_{kk} - G_{ke}\,G_{ee}^{+}\,G_{ek}$. In an intercept-only design $G$'s
blocks on $(q, q)$, $(q, e)$ and $(e, e)$ are $\Delta_q$, $C_{qe}$ and $\Delta_e$, so $S$'s block on
$q$ is $\Delta_q - C_{qe}\,\Delta_e^{+}\,C_{eq}$. Off the diagonal, the entries are
$-\sum_l C_{qe}[j,l]\,C_{qe}[k,l]\,\Delta_e^{+}[l] \le 0$. Every observation has exactly one level
of each term, so summing the cross-tabulation over one term's levels gives the other's level
weights: $\sum_k C_{qe}[k,l] = \Delta_e[l]$ and $\sum_l C_{qe}[j,l] = \Delta_q[j]$. A weightless
level $l$ of $e$ has $\Delta_e^{+}[l] = 0$ and a zero column $C_{qe}[\cdot, l]$, so in every case
$C_{qe}[j,l] \sum_k C_{qe}[k,l]\,\Delta_e^{+}[l] = C_{qe}[j,l]$, and row $j$ sums to
$\Delta_q[j] - \sum_l C_{qe}[j,l] = 0$. ∎

With slopes, $e$ has several channels and a pair sees only one of them: the complement is then
$\Delta_q$ less that channel's share, not all of $S_{qq}$ (chapter 6).

**Relied on by.** `crates/within/src/precond/schwarz/pairs.rs`: `BlockShape::Complement`, factored by
`approx_chol::factorize_complement`.

---

## A.6 The partition of unity and the additive Schwarz operator

**Setting.** Subdomains $i$, each with a map $X_i$ from the unknowns to its own, a symmetric positive
semidefinite local solve $B_i$ and a weight $\omega_i > 0$; $M^{-1} = \sum_i \omega_i X_i^\top B_i X_i$.
$X_i = R_i$, whose rows each select one DOF, or $T^\top R_i$ for a covariate two terms share (chapter 6,
6.8). A DOF is **full** if the weights of its subdomains add up to 1, and no DOF's add up to more.
$\Delta$ is the diagonal of $G$ on the kept DOFs.

**Proposition.**
1. $M^{-1}$ is symmetric positive semidefinite.
2. Raise all weights together from 0; whenever a DOF is full, its subdomains keep their weight and the
   others rise on. In the result every subdomain $i$ has a full DOF on which no weight is larger than
   $\omega_i$. Only one set of weights has that property, the **max-min fair** one: no other can raise a
   weight without lowering one that is no larger. Its least weight is $1/\max_j c_j$, for $c_j$ the
   number of subdomains of DOF $j$.
3. If $B_i = H_i^{+}$ and $X_i S X_i^\top \preceq H_i$ for the subdomains $i \in I$, their terms add at most
   $\sum_{i \in I} \omega_i$ to $\lambda_{\max}(M^{-1}S)$. If each subdomain holds every DOF with
   $S_{jj} > 0$ of some kept channel that has one, the sum of all weights is at most the number of kept
   channels.
4. Let $B_i = H_i^{+}$ with $X_i = R_i$ for pairs, complements and level blocks, and let the weights of
   these add up to at least $\tau$ on every DOF with $S_{jj} > 0$. Then the least nonzero eigenvalue of
   $M^{-1}S$ is at least $\tau/2$ times that of $\Delta^{+}S$.
5. A subdomain whose weights differ by DOF, $\Omega$ on both sides of $H^{+}$, has no bound as in part 3: its
   term alone has $\lambda_{\max} \ge \frac{(\Omega v)^\top S_{ii}\, \Omega v}{v^\top H v}$ for every
   $v \neq 0$ in $\mathrm{range}\, H$, $S_{ii} = R_i S R_i^\top$.

**Proof.**
1. Each term is symmetric, and $v^\top X_i^\top B_i X_i v = (X_i v)^\top B_i (X_i v) \ge 0$. A sum of
   symmetric PSD matrices is symmetric PSD.
2. When $i$ stops, a DOF of it has just become full; the other weights there stopped before, at less, or stop
   now, at the same. Let $\omega$ have the property and let $\omega'$, also adding up to at most 1 on each DOF,
   have $\omega'_i > \omega_i$. On $i$'s full DOF, $\sum \omega' \le 1 = \sum \omega$, so some subdomain
   $k$ there has $\omega'_k < \omega_k \le \omega_i$. If $\omega'$ has the property too and
   $\omega' \ne \omega$, take the subdomain where they differ with the least of the two weights,
   and let it be $\omega_i < \omega'_i$, else swap names: $\omega'_k < \omega_k \le \omega_i$ contradicts
   the choice. All weights rise until the first DOF is full, at $1/\max_j c_j$, and no set has a larger least
   weight, as $c_j$ of them add up to at most 1.
3. $M^{-1}S$ has the nonzero eigenvalues of $\sum_i \omega_i Y_i^\top Y_i$ with $Y_i = B_i^{1/2} X_i S^{1/2}$. For
   $i \in I$, $Y_i Y_i^\top = H_i^{+1/2} X_i S X_i^\top H_i^{+1/2} \preceq I$, so its term has norm at most
   $\omega_i$. Pick such a DOF of each kept channel: every subdomain holds one of them, and the weights on each add
   up to at most 1.
4. Each such $H_i$ has $H_i \preceq 2\Delta_i$, $\Delta_i$ being $\Delta$ on its DOFs: a pair block
   $\begin{pmatrix} \Delta_q & C \\ C^\top & \Delta_r \end{pmatrix}$ because flipping the sign of $C$
   leaves it PSD, a complement and a level block of $S$ because they are $\Delta_i$ less a PSD part, a
   term's channels being orthogonal (A.2). Let $x = Su$. If
   $H_i z = 0$, then $S R_i^\top z = 0$: for pairs and complements as $R_i S R_i^\top \preceq H_i$, for level
   blocks one block at a time. So $R_i x \perp \ker H_i$, and
   $(R_i x)^\top H_i^{+} R_i x = \max_y\, 2 y^\top R_i x - y^\top H_i y \ge
   \max_y\, 2 y^\top R_i x - 2 y^\top \Delta_i y = \tfrac12 (R_i x)^\top \Delta_i^{+} R_i x$, as $x$ is 0
   where $S_{jj}$ is, and so where $\Delta$ is. Weighted and summed,
   $x^\top M^{-1} x \ge \frac{\tau}{2} x^\top \Delta^{+} x$ on the range of $S$; with $x = S^{1/2}w$, that is the claim.
5. $\Omega H^{+} \Omega S_{ii}$ has the nonzero eigenvalues of
   $Z = H^{+1/2} \Omega S_{ii} \Omega H^{+1/2}$, and $y = H^{1/2} v$ gives $H^{+1/2} y = v$, so
   $y^\top Z y / y^\top y$ is the quotient claimed. ∎

**In `within`.** Parts 3 and 4 are about exact local solves; `within`'s are approximate (chapter 4), but for the
level blocks. A singular one's inverse is not $H^{+}$, but agrees with it as a quadratic form on
$\mathrm{range}\, H$, which is all part 4 uses.

Part 3 covers the pairs and the shared covariates: $G_{qr}$ and a complement leave out part of $e$'s
Schur term, which is PSD, so both are at least $S$ on their DOFs, and a shared covariate's $H$ meets
$T^\top S T \preceq H$ (6.8). It does not cover the level blocks, which leave out how levels couple. Every kept
channel $q$ has a complement subdomain that holds $q$ alone, and all its DOFs with $S_{jj} > 0$ lie in the same
subdomains. That subdomain's full DOF is one of $q$'s, so all of them are full: $\tau = 1$ without shared
covariates, and with them, 1 less their weights.

Part 5 is what happens to a pair with $c_q \neq c_r$ under weights $1/\sqrt{c_j}$. Where few rows tell $q$
from $r$, take $v$ that raises some levels of $q$ and lowers those of $r$ they go with: $v^\top G_{qr} v$ is
small, but $\Omega v$, which raises and lowers by different amounts, changes the fit unless $e$ absorbs it.

**Relied on by.** The weights in `crates/schwarz-precond/src/overlap.rs` and the apply in
`crates/schwarz-precond/src/schwarz/preconditioner.rs`.

---

## A.7 A kept pair's block of S, and the block within uses

**Setting.** An intercept-only design; $p = (q, r)$ a pair of kept terms; $G_{pp}$ its pair block
of $G$ (written $G_{qr}$ in chapter 3), of factor width 2; $Q = G_{pe}\,G_{ee}^{+}\,G_{ep}$, $e$'s
Schur term on the pair (written $Q_{qr}$ in chapter 3); and, by A.4, $S$'s block on the pair
$S_{pp} = G_{pp} - Q$.

**Proposition.**
1. $Q \succeq 0$, so $G_{pp} \succeq S_{pp}$.
2. A matrix of factor width at most 2 whose off-diagonal pattern is connected (irreducible) has a
   kernel of dimension at most 1. $S_{pp}$ can break this, so in general $S_{pp}$ does not have
   factor width 2.
3. $\ker G_{pp} \subseteq \ker Q$, and with $K = G_{pp}^{+1/2}\,Q\,G_{pp}^{+1/2}$, the matrix
   $S_{pp}$ factors as $G_{pp}^{1/2}\,(I - K)\,G_{pp}^{1/2}$, with $0 \preceq K \preceq I$ on
   $\mathrm{range}\, G_{pp}$. Let $U$ be the span of $K$'s eigenvectors in $\mathrm{range}\, G_{pp}$
   with eigenvalue below 1. On $U$, $(I - K)^{-1} = \sum_{j \ge 0} K^j$; for every
   $v = G_{pp}^{1/2}u$ with $u \in U$, $x = G_{pp}^{+1/2}\bigl(\sum_j K^j\bigr)G_{pp}^{+1/2}v$
   solves $S_{pp}x = v$; and the zeroth term of that series is $G_{pp}^{+}v$.

**Proof.**
1. $Q = (G_{ee}^{+1/2} G_{ep})^\top (G_{ee}^{+1/2} G_{ep}) \succeq 0$.
2. Let $A = VV^\top$ with at most two nonzeros per column $v_k$, on rows $i_k, j_k$. Since
   $x^\top A x = \lVert V^\top x \rVert^2$, $x \in \ker A$ iff $v_k^\top x = 0$ for every $k$. Join
   $i_k$ and $j_k$ by an edge whenever both entries of $v_k$ are nonzero. A nonzero $A_{ij}$,
   $i \ne j$, needs such a column, so a connected off-diagonal pattern makes this graph connected.
   Along an edge, $v_{k,i_k} x_{i_k} + v_{k,j_k} x_{j_k} = 0$ fixes $x_{j_k}$ from $x_{i_k}$; along a
   spanning tree, one entry fixes all of $x$. So $\dim\ker A \le 1$.
   In chapter 2's example, $S_{pp}$ for $(F, Y)$ is all of $S$: every off-diagonal entry is
   nonzero, and its kernel has dimension 2.
3. If $G_{pp} x = 0$ then $0 \le x^\top Q x = -x^\top S_{pp} x \le 0$, so $x^\top Q x = 0$ and,
   $Q$ being PSD, $Qx = 0$. Hence $Q$ acts on $\mathrm{range}\, G_{pp}$ and
   $G_{pp}^{1/2} K G_{pp}^{1/2} = Q$, giving the factorization. $K \succeq 0$ as a congruence of
   $Q$. For $y \in \mathrm{range}\, G_{pp}$ and $x = G_{pp}^{+1/2} y$:
   $y^\top K y = x^\top Q x \le x^\top G_{pp} x = y^\top y$, so $K \preceq I$ there. $K$ is
   symmetric and maps $\mathrm{range}\, G_{pp}$ to itself, so $U$ is invariant, and on it the
   eigenvalues of $K$ lie in $[0, 1)$: the series converges to $(I - K)^{-1}$, which maps $U$ to
   $U$. For $v = G_{pp}^{1/2}u$: $G_{pp}^{+1/2}v = u$, as $u \in \mathrm{range}\, G_{pp}$; then
   $w = (I - K)^{-1}u \in U$, and with $P = G_{pp}^{1/2}G_{pp}^{+1/2}$ the projection onto
   $\mathrm{range}\, G_{pp}$, $S_{pp}\,G_{pp}^{+1/2}w = G_{pp}^{1/2}(I - K)\,Pw
   = G_{pp}^{1/2}(I - K)w = G_{pp}^{1/2}u = v$. ∎

**Remark.** $K$'s eigenvalue-1 directions are the images under $G_{pp}^{1/2}$ of the kernel
$S_{pp}$ has beyond $G_{pp}$'s: directions $e$ absorbs completely. There the series diverges and
$S_{pp}$ has nothing to invert, while $G_{pp}^{+}$ still acts. $S_{pp}$ being singular, the
proposition gives a solution, not an inverse: $G_{pp}^{+1/2}(I - K)^{+}G_{pp}^{+1/2}$ is in general
not $S_{pp}^{+}$. In the example $K$ has eigenvalues $0$, $0.75$ and $1$ on
$\mathrm{range}\, G_{FY}$; the 1 is raising all firms and all years together.

**Relied on by.** `crates/within/src/precond/schwarz/pairs.rs`: `BlockShape::Kept`, factored by
`approx_chol::factorize_with`.

---

## A.8 Eliminating vertices of a Laplacian leaves a Laplacian

**Setting.** $L$ the Laplacian of a graph with edge weights $w_{ij} \ge 0$: symmetric, off-diagonal
entries $-w_{ij} \le 0$, every row summing to 0. Eliminating a vertex $v$ with $L_{vv} > 0$ replaces
$L$ by its Schur complement onto the other vertices,
$L'_{ij} = L_{ij} - L_{iv} L_{vj} / L_{vv}$.

**Proposition.**
1. $L'$ is a Laplacian: eliminating $v$ removes its star and adds the clique on its neighbors with
   weights $w_{vi} w_{vj} / L_{vv}$. So the Schur complement of $L$ onto any vertex set is a
   Laplacian, and in particular keeps factor width 2.
2. If the vertices of a set $F$ share no edges (an independent set, such as one side of a
   bipartite graph), eliminating them one after another uses each one's original diagonal as its
   pivot, and the result is $L$ with every star of $F$ replaced by its clique, in any order.

**Proof.**
1. Symmetry is clear. For $i \ne j$, $L'_{ij} = -w_{ij} - w_{iv} w_{vj} / L_{vv} \le 0$: the old
   edge plus the clique edge. Row $i$ of $L'$ sums to
   $\sum_{j \ne v} L_{ij} - \frac{L_{iv}}{L_{vv}} \sum_{j \ne v} L_{vj}
   = (0 - L_{iv}) - \frac{L_{iv}}{L_{vv}}(0 - L_{vv}) = 0$. A vertex with $L_{vv} = 0$ has no
   edges, and eliminating it changes nothing. Eliminating a set is a sequence of single
   eliminations (Schur complements compose), each leaving a Laplacian. A Laplacian is
   $\sum w_{ij}\chi_{ij}\chi_{ij}^\top$, with two nonzeros per $\chi$: factor width 2.
2. Eliminating $v$ changes only entries among $v$'s neighbors. None of them is in $F$, so the
   rows of the other vertices of $F$ are untouched when their turn comes: same pivot, same star. ∎

The sampled variant replaces each clique by a clique tree whose expected Laplacian is the clique,
and a tree's Laplacian is a Laplacian too, so every sample stays in the class (Gao, Kyng and
Spielman, 2023). Chapter 6 extends part 1 to blocks that are only scaled to dominance.

**Relied on by.** approx-chol 0.11.7, `src/factor/schur.rs` and `src/factor/block_elimination.rs`
(the eliminated side's stars), `src/factor/cholesky/approximate.rs` (the elimination of what is left).

---

## A.9 The kernel rule

**Setting.** $A$ an $n \times m$ matrix (here $A_r$), $N$ a symmetric PSD $m \times m$ matrix (here
the applied preconditioner $M^{-1}$), $\mathcal R = \mathrm{range}\, N$. Modified LSMR builds its
basis vectors as $N$ applied to a vector (Arridge, Betcke and Harhanen 2014, algorithm 2), so from
a cold start its iterates lie in $\mathcal R$.

**Proposition.**
1. At a minimizer $x^\ast$ of $\lVert b - Ax \rVert$ over $x \in \mathcal R$, the gradient in $N$'s
   metric vanishes: $N A^\top (b - A x^\ast) = 0$.
2. Every such minimizer solves the normal equations $A^\top(b - Ax^\ast) = 0$, for every $b$, if and
   only if $\ker N \cap \mathrm{range}\, A^\top = \lbrace 0 \rbrace$.
3. *(Schwarz.)* Let $A = A_r$, $N = M^{-1} = \sum_i \omega_i X_i^\top B_i X_i$ as in A.6, and
   suppose that every kept channel $q$ has a subdomain with a channel $c$ of $e$ (a complement,
   operator $H = \Delta_q - C_{qc}\Delta_c^{+}C_{cq}$), on which $\ker B_i \subseteq \ker H$. Then
   $\ker M^{-1} \subseteq \ker A_r$, so the condition of part 2 holds.

**Proof.**
1. Optimality over the subspace $\mathcal R$ means $A^\top(b - Ax^\ast) \perp \mathcal R$. As $N$ is
   symmetric, $\mathcal R^\perp = \ker N$.
2. The fits reachable from $\mathcal R$ are $A\mathcal R$; from all $x$, $\mathrm{range}\, A$.
   If $A\mathcal R = \mathrm{range}\, A$, the restricted minimum equals the unrestricted one,
   so $x^\ast$ is a least-squares solution. If $A\mathcal R \subsetneq \mathrm{range}\, A$,
   take $b \in \mathrm{range}\, A \setminus A\mathcal R$: the unrestricted minimum is 0, the
   restricted one is not (a subspace is closed), and a least-squares solution would have residual
   0, so $x^\ast$ is none. Finally, $A\mathcal R = \mathrm{range}\, A$ iff
   $\mathcal R + \ker A = \mathbb R^m$ iff its orthogonal complement
   $\ker N \cap \mathrm{range}\, A^\top$ is $\lbrace 0 \rbrace$.
3. $v^\top M^{-1} v = \sum_i \omega_i (X_i v)^\top B_i (X_i v)$ is a sum of nonnegative terms, so
   $M^{-1}v = 0$ forces each to vanish and, $B_i$ being PSD, $B_i X_i v = 0$ for every $i$. Take a
   kept channel $q$ and its complement subdomain: $X_i v = v_q$ lies in $\ker B_i \subseteq \ker H$, so $H v_q = 0$. Write $A_q$, $A_c$ for the columns of $q$ and $c$ in $A$ and $P_c$ for the
   projection onto $\mathrm{range}\, A_c$; then $H = A_q^\top (I - P_c) A_q$, and
   $\lVert (I - P_c)A_q v_q \rVert^2 = v_q^\top H v_q = 0$ gives
   $A_q v_q \in \mathrm{range}\, A_c \subseteq \mathrm{range}\, A_e$. Summing over the kept
   channels, $A_k v \in \mathrm{range}\, A_e$, so $A_r v = (I - P_e)A_k v = 0$. ∎

**Consequence.** Part 1 holds whether or not the condition of part 2 does: a stopping test in
$N$'s metric cannot tell the two cases apart; a measured $A^\top r$ can. Directions of $\ker N$
inside $\ker A$ are harmless, since they are orthogonal to $\mathrm{range}\, A^\top$. `within`'s
Schwarz meets part 3's hypotheses: every kept channel pairs with each of $e$'s channels, and a local
solve keeps its operator's kernel or, clamped or grounded, less. Part 3 can fail
only through a local solve with a kernel its operator lacks, such as a grounded component inside
the floating band. In chapter 2's example with exact local solves,
$\ker M^{-1} = \mathrm{span}(1,1,-1,-1)$, which lies in $\ker S = \ker A_r$.

**Relied on by.** The audits of `crates/schwarz-precond/src/lsmr.rs`, which measure the
unpreconditioned gradient, and the start's hidden-gradient check in `lsmr/bidiag.rs`; `mlsmr`'s
doc comment states part 2 as its contract.

---

## A.10 The certified stop bounds the backward error

**Setting.** $r = b - Ax$, $\tau \ge 0$, and $\nu$ with $0 < \nu \le \lVert A \rVert_2$.

**Proposition.**
1. If $\lVert r \rVert \le \tau \lVert b \rVert$, then $x$ solves $\min_x \lVert (b - \delta b) - Ax \rVert$
   exactly, with $\lVert \delta b \rVert \le \tau \lVert b \rVert$.
2. If $\lVert A^\top r \rVert / (\nu \lVert r \rVert) \le \tau$, then $x$ solves
   $\min_x \lVert b - (A + E)x \rVert$ exactly, with $\lVert E \rVert_2 \le \tau \lVert A \rVert_2$.

**Proof.**
1. Take $\delta b = r$: then $(b - \delta b) - Ax = 0$.
2. Take $E = -\,r\,r^\top A / \lVert r \rVert^2$, so $A + E = (I - rr^\top/\lVert r \rVert^2)A$, the
   projection $P$ onto $r^\perp$ applied to $A$. The new residual is
   $\tilde r = b - PAx = r + r\,(r^\top A x)/\lVert r \rVert^2$, a multiple of $r$, so
   $(A + E)^\top \tilde r = A^\top P \tilde r = 0$: $x$ satisfies the normal equations of
   $A + E$. And $\lVert E \rVert_2 = \lVert A^\top r \rVert / \lVert r \rVert$ (a rank-one matrix),
   so $\lVert E \rVert_2 / \lVert A \rVert_2 = \lVert A^\top r \rVert / (\lVert A \rVert_2 \lVert r \rVert)
   \le \lVert A^\top r \rVert / (\nu \lVert r \rVert) \le \tau$. ∎

**Relied on by.** `Tolerances::certify` in `crates/schwarz-precond/src/lsmr/recurrence.rs`,
with $\nu$ from `norm_floor` (for `within`, `crates/within/src/system/operator.rs`).

---

## A.11 Signed pair blocks: scale, switch, or eliminate signed

**Setting.** A **dominance scaling** of a symmetric $A$ is a positive diagonal $\Lambda$ with
$\Lambda A \Lambda$ weakly diagonally dominant (WDD): each diagonal entry at least the sum of its
row's off-diagonal magnitudes. For symmetric $A$, having one is equivalent to factor width at most
2 (Boman, Chen, Parekh and Toledo, 2005), which is cited here, not proved.

**Proposition.**
1. Every channel pair block $G_{qr}$ has factor width at most 2, and so has a dominance scaling.
2. The complement of a pair of $e$'s channel $c$ with a kept channel $q$ onto $q$ has factor width at
   most 2, and so has a dominance scaling.
3. If $\Lambda A \Lambda$ is balanced, with $\sigma$ switching it to a Z-matrix, then
   $\tilde A = \sigma \Lambda A \Lambda \sigma$ is SDDM, and $Ax = b$ iff
   $\tilde A \tilde x = \sigma \Lambda b$ with $x = \Lambda \sigma \tilde x$.
4. **Signed step.** Eliminate $v$, $a_{vv} > 0$, from a WDD $A$ with surpluses $s_i \ge 0$. Draw A.8's
   clique tree on $v$'s star with weights $|a_{vi}|$, and $s_v$ to a ground vertex if $s_v > 0$, and
   give each sampled edge $\{i, j\}$ the sign of $-a_{vi} a_{vj}$, the clique entry it replaces. The
   sampled matrix is WDD and its expectation is the Schur complement. If $A$ is connected and not
   floating (remark below), no component of the sampled matrix floats.

**Lemma.** Eliminating a vertex of a WDD matrix (taking the Schur complement onto the others)
leaves a WDD matrix.

*Proof of the lemma.* Eliminate $v$ with $a_{vv} > 0$ (if $a_{vv} = 0$, WDD forces row $v$ to be 0 and
nothing changes). For $i \ne v$, the new diagonal is $a_{ii} - a_{iv}^2 / a_{vv}$ and the new
off-diagonal row sum is at most
$\sum_{j \ne i, v} |a_{ij}| + \frac{|a_{iv}|}{a_{vv}} \sum_{j \ne i, v} |a_{vj}|
\le \sum_{j \ne i, v} |a_{ij}| + \frac{|a_{iv}|}{a_{vv}} (a_{vv} - |a_{vi}|)$.
The new surplus is therefore at least $a_{ii} - \sum_{j \ne i} |a_{ij}| \ge 0$. ∎

**Proof.**
1. $G_{qr} = V_{qr}V_{qr}^\top$ with two nonzeros per column of $V_{qr}$.
2. Let $A$ be the pair block and $\Lambda$ a dominance scaling of it (by 1). The Schur complement
   commutes with the scaling: the complement of $\Lambda A \Lambda$ onto $q$'s side is
   $\Lambda_q H \Lambda_q$, where $H$ is $A$'s complement. By the lemma, applied one vertex at a
   time, it is WDD, so $\Lambda_q$ is a dominance scaling of $H$.
3. Switching and positive scaling are congruences by invertible diagonals; switching preserves the
   magnitudes, hence dominance, and makes the off-diagonal entries nonpositive.
4. Write $A = R + Z$, where $Z$ holds $v$'s star: its entries $a_{vi}$, $|a_{vi}|$ on each neighbor's
   diagonal, and $a_{vv} = \sum_i |a_{vi}| + s_v$. $R$ is WDD with $A$'s other surpluses and a zero row
   $v$, so the complement of $A$ is $R$ plus that of $Z$. Switched by $\sigma_v = 1$,
   $\sigma_i = -\mathrm{sign}(a_{vi})$, $Z$ is a Laplacian star with its ground row removed. A.8 gives its
   clique, and the clique tree's expectation is that clique. Switching back is linear, keeps
   magnitudes, and gives edge $\{i, j\}$ the sign of $-\sigma_i \sigma_j$, that of $-a_{vi} a_{vj}$. Adding
   $R$ keeps both properties: where entries $a, b$ of opposite sign meet, the diagonals add up and the
   row's magnitude drops by $|a| + |b| - |a + b| = 2\min(|a|, |b|)$, which becomes surplus at both ends.

   Suppose a component $K$ of the sampled matrix floats. It has no surplus, so nothing cancelled at its
   vertices and none has an edge to the ground. It contains a neighbor of $v$, since $A$ is connected,
   and so the whole tree, and $s_v = 0$; so $K$ is all of $A$ but $v$. The signature that switches $K$
   agrees with $\sigma$ on the tree up to a global sign, so it extends to $v$ and switches $A$, which has
   no surplus either: $A$ floats. ∎

**Remark.** A WDD component that is balanced and has zero surplus everywhere after scaling is
**floating**: switched, it is a Laplacian with null vector 1. Any positive surplus, or any
frustration, makes it nonsingular (approx-chol's glossary, *Singularity and gauges*).

**Relied on by.** approx-chol 0.11.7: `src/sgdd/scaling.rs` (the scaling and its certificate),
`src/sgdd/reduction.rs` (switching), `src/factor/sign.rs` (signed elimination, part 4); `within`'s
`crates/within/src/config.rs` (`ScalingConfig`), `precond/schwarz/pairs.rs` (`factor_config`, which
names signed elimination) and `precond/schwarz.rs` (the warning on a clamp).
