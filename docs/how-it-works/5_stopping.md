# 5. Stopping

[Overview](../0_overview.md) · [1 The problem](1_problem.md) · [2 Eliminating the largest term](2_elimination.md) · [3 Preconditioning](3_preconditioning.md) · [4 Local solves](4_local_solves.md) · **5 Stopping** · [6 Slopes](6_slopes.md) · [Proofs](../appendix_proofs.md)

An iterative solver has to decide when to stop, and the cheap way to decide can be wrong. LSMR
tracks estimates of its own progress at no cost, but with a preconditioner those estimates live
in the preconditioner's geometry, not the problem's. `within` therefore lets the estimates only
*ask* for a stop, and grants it only when a **measurement** of the actual residual and gradient
meets the tolerance. A solve that reports `converged` has passed that measurement: its answer is
the exact solution of a problem within the tolerance of the one asked.

Symbols follow the [glossary](../../GLOSSARY.md).

| Symbol | Meaning |
|---|---|
| $x_k$, $r_k = b - A_r x_k$ | iterate, residual |
| $A_r^\top r_k$ | normal-equation residual (the gradient) |
| $\hat A = A_r (M^{-1})^{1/2}$ | the operator LSMR effectively sees (chapter 3), through the PSD root of the applied $M^{-1}$ |
| $\nu$ | a lower bound on $\lVert A_r \rVert_2$ (the column-norm floor) |
| `tol` | the tolerance (default $10^{-9}$) |

---

## 5.1 What LSMR knows, and why it is not enough

At every iteration LSMR's recurrence gives two numbers for free: an estimate of
$\lVert r_k \rVert$ and an estimate of the normal-equation residual. With a preconditioner the
second one is $\lVert \hat A^\top r_k \rVert = \lVert (M^{-1})^{1/2} A_r^\top r_k \rVert$: the
gradient **in the $M^{-1}$ metric**, a seminorm where $M^{-1}$ is singular. As Arridge, Betcke and Harhanen note for the factorization-free method,
it minimizes the residual of the preconditioned normal equations, which "does not immediately
relate to the original problem".

Three things can separate the estimate from the truth:

- **The metric.** $\lVert (M^{-1})^{1/2} g \rVert$ and $\lVert g \rVert$ can differ by large factors. On
  the benchmark panels of [#606](https://github.com/py-econometrics/within/issues/606) the metric
  read the **backward error** (how far $A_r$ would have to move for $x_k$ to be exact, relative
  to its size; 5.3) 100–170× above the unpreconditioned one, so a solve stopping on the metric
  estimate ran far past the tolerance asked.
- **The scale.** A relative test needs $\lVert \hat A \rVert$, which is unknown. A running
  estimate of it can overstate it by orders of magnitude, and an overstated norm makes a stop look
  earned when it is not ([#455](https://github.com/py-econometrics/within/issues/455)).
- **Drift.** The recurrence's estimates accumulate rounding and can drift from the iterate they
  describe.

## 5.2 Trigger and audit

So the estimates only **trigger**. A **pass** is one run of the bidiagonalization from a start
($x = 0$, a warm start, or a restart, 5.5). Each iteration of a pass checks two legs:

- the residual estimate against $\mathtt{tol}\cdot\lVert b \rVert$;
- the backward-error estimate $\lVert \hat A^\top r_k \rVert / (\lVert \hat A \rVert\, \lVert r_k \rVert)$
  against a trigger level, initially `tol`. For $\lVert \hat A \rVert$ it uses the largest column
  norm of the bidiagonal matrix seen so far, the **$\lVert \hat A \rVert$ estimate**: a lower bound
  on the true norm, so the estimate cannot look better than the stream's own.

A trigger asks for an **audit**, which measures the current $x_k$:

1. one product with $A_r$ gives the true residual $r = b - A_r x_k$;
2. if $\lVert r \rVert$ alone does not meet the tolerance, one product with $A_r^\top$ gives the
   true, **unpreconditioned** gradient $A_r^\top r$.

Two matrix products, about one iteration's work, and the decision rests on them alone. An audit
that ends the pass is an **exit audit**.

## 5.3 The certified stop

The audit **certifies** the stop when either leg holds on the measured values:

- **residual:** $\lVert r \rVert \le \mathtt{tol}\cdot\lVert b \rVert$; or
- **backward error:** $\lVert A_r^\top r \rVert / (\nu\, \lVert r \rVert) \le \mathtt{tol}$, with
  $\nu \le \lVert A_r \rVert_2$.

Either one means $x_k$ is the **exact** least-squares solution of a nearby problem: of $b$ moved by
at most `tol` relative to its norm, or of $A_r$ moved by at most `tol` relative to its norm
([A.10](../appendix_proofs.md#a10-the-certified-stop-bounds-the-backward-error)). The second is
the classical stopping rule of LSQR and LSMR, made safe by a floor: dividing by a lower bound
$\nu$ instead of the true norm can only overstate the backward error, so a certified stop never
claims more than it has. `within` takes $\nu$ as the largest column norm of $A_r$,
$\sqrt{\max_j S_{jj}}$ less its summed slack (the column's rounding slacks over the levels where
its part survives), already known from building $\mathrm{diag}(S)$: never above
$\lVert A_r \rVert_2$ while the rounding stays inside the slack, and within 1.07× of it on the
benchmark designs. The tolerance asked is the
tolerance certified, but for rounding (5.5).

## 5.4 Calibration: learning the metric's bias

If the metric estimate reads, say, 100× above the true backward error, a trigger at `tol` comes
far too late. `within` measures the bias instead of guessing it. A **calibration audit** is an
audit made mid-pass that, when it does not certify, moves the trigger rather than ending the
pass:

$$
\text{trigger} \leftarrow \mathtt{tol}\cdot\frac{\text{metric estimate}}{\text{measured backward error}} ,
$$

the metric level at which the true backward error should meet `tol`. The first pass makes an early
one when the estimate falls to 100× its trigger, which was chosen on #606's panels: at 10× or 1000×
they cost more iterations than at 100× (47,200 and 31,071 against 21,776). The bias drifts as the
solve goes on, so audits can miss `tol` by a percent several times in a row. Nothing limits their
number but the iterations: at most one each, and none after the estimate reads below `tol`. An
audit that shows the estimate reading *better* than the truth at a trigger (drift, not bias) ends
the pass instead. On #606's 19 panels at `tol` $10^{-8}$, under the ladder and under Schwarz from
the start, calibration took the total from 73,264 iterations to 21,776, every stop certified
([#619](https://github.com/py-econometrics/within/issues/619)).

## 5.5 Refuted stops, restarts, and false convergence

An audit that ends a pass without certifying **refutes** the stop. LSMR then **restarts** from
$x_k$: a fresh bidiagonalization on the measured residual, with the trigger tightened by the
measured ratio of the metric backward error to the unpreconditioned one (never looser than
`tol`). A run restarts at most twice. If its last audit still refutes, it ends in **false
convergence**, reported as `Floor` (5.6).

Rounding alone can cause that: `f64` holds $A_r x_k$ only to about $\varepsilon \lVert b \rVert$,
$\varepsilon \approx 2.2 \times 10^{-16}$, so where the terms explain the response almost fully, as
one computed in `float32`, no $x$ may meet `tol`. A last audit that misses `tol` by at most
$\varepsilon\, \lVert b \rVert / \lVert r \rVert$ therefore certifies. Only the last one allows for it,
so no solve ends early on it. Terms several times the size of the response that cancel round by
more, and such a solve can still end at a floor.

False convergence ends the solve under `Adaptive` too: only a stall moves it from the diagonal to
Schwarz (chapter 3, 3.2), even where Schwarz would certify. In a test on small panels with weights
up to 16 decades apart, that left 13 of 1885 solves uncertified; `Additive` certified all of them
([#719](https://github.com/py-econometrics/within/issues/719)).

Why can the estimate be small while the truth is not, beyond bias and drift? Because $M^{-1}$ can
have a kernel. From a cold start, modified LSMR's iterates lie in $\mathrm{range}\, M^{-1}$
(restarts keep them there), and at the best
point of that subspace the gradient in the $M^{-1}$ metric is exactly zero
([A.9](../appendix_proofs.md#a9-the-kernel-rule)). That point solves the normal equations for
every right-hand side if and only if

$$
\ker M^{-1} \cap \mathrm{range}\, A_r^\top = \lbrace 0 \rbrace .
$$

When this fails, the metric gradient vanishes but the true one does not, and only the audit's
unpreconditioned gradient can see it. A direction of $\ker M^{-1}$ that lies in $\ker A_r$ is
harmless: it changes nothing the fit can see. Each rung keeps its kernel there by construction:

- **Diagonal rung:** an absorbed column (chapter 2) has $S_{jj} = 0$, so its coordinate is in
  $\ker M^{-1}$; the column is zero, so it is also in $\ker A_r$.
- **Schwarz rung:** floating local solves (chapter 4, 4.2) give $M^{-1}$ the directions that every
  subdomain's local solve ignores. Every kept term shares a subdomain with $e$, and the kernel of
  that complement holds only directions $e$ already explains, so as long as no local solve has a
  kernel its operator lacks, $\ker M^{-1} \subseteq \ker A_r$
  ([A.9](../appendix_proofs.md#a9-the-kernel-rule), part 3). In the example, with exact local
  solves, $\ker M^{-1} = \mathrm{span}(1, 1, -1, -1)$ on F1, F2, Y1, Y2: raising both firms and
  lowering both years, which lies in $\ker S$ (chapter 2, 2.4).

The harmful case needs a local solve with a kernel its operator lacks: for instance a slope
component whose surplus is so small that it is treated as floating (chapter 6, 6.7), or a factor
damaged by rounding. Nothing in the construction produces it, and nothing in the metric would
notice it; the audit is what does.

All this holds for the weights the map was built under. Reused under others, a map keeps its own
kernel: it does not act on a level that had no weight at the build. Where such levels have weight
now, the solve can end in false convergence; rebuild the map from the new weights
([#714](https://github.com/py-econometrics/within/issues/714)).

## 5.6 What a solve reports

| Field | Meaning |
|---|---|
| `stop` | why the solve ended (below) |
| `backward_error` | measured at $x_k$ where it certified the solve (5.3) and, at the cost of about an iteration, where the solve did not converge; none where $\lVert r \rVert$ certified it, at `Exact` and `StartRefuted`, and where it overflowed |
| `converged` | computed from `stop`: `Converged` or `Exact` |
| `iterations` | summed over passes, restarts and ladder rungs |
| `normal_eq_residual` | usually the recurrence's $\lVert \hat A^\top r_k \rVert / \lVert \hat A^\top b \rVert$: relative normal-equation residual **in the $M^{-1}$ metric**, an estimate, not the certified quantity; after a final refuted audit, that metric quantity measured at $x_k$ instead; at a start with $\alpha_1 = 0$, the unpreconditioned $\lVert A_r^\top r \rVert / \lVert A_r^\top b \rVert$, measured; NaN where no relative value exists |

`normal_eq_residual` is the quantity LSMR tracks for free at every iteration. Only `backward_error`
compares with `tol`; `normal_eq_residual` can be tens of times smaller or larger.

| `stop` | The solve ended |
|---|---|
| `Converged(Residual)` | certified by $\lVert r \rVert$ (5.3) |
| `Converged(BackwardError)` | certified by the backward error |
| `Exact` | with nothing to solve for: $b$ or the start's residual is exactly zero |
| `IterationLimit` | at `maxiter`, also where a refuted stop had a restart left |
| `Floor` | refuted after its restarts by more than rounding (5.5), or at a start with a zero metric gradient |
| `StartRefuted` | certified, but the solution of a solve from a start fits worse than zero does, or its `x` does not give its `demeaned`: LSMR cannot see either |
| `Interrupted(reason)` | by the call's `Control`, at the last iterate, not certified |

In Python, `stop` is the name in snake case, and a missing `backward_error` is NaN.

---

## In the code

| Step | Where |
|---|---|
| The pass loop: calibration and exit audits, restarts | `crates/schwarz-precond/src/lsmr.rs` (`pass`, `Column::passes`, `MAX_RESTARTS`) |
| A pass's trigger: its legs, the early audit, recalibration | `crates/schwarz-precond/src/lsmr/trigger.rs` (`Trigger`, `CALIBRATION_LEVEL`) |
| Estimates, certification | `crates/schwarz-precond/src/lsmr/recurrence.rs` (`Recurrence`, `Tolerances`) |
| Measured residual, unpreconditioned gradient, the start's hidden gradient | `crates/schwarz-precond/src/lsmr/bidiag.rs` |
| $\nu$ for $A_r$: the largest column norm | `crates/within/src/system.rs` (`Design::reduce`), read by `crates/within/src/system/operator.rs` (`norm_floor`) |
| Stop reasons | `crates/schwarz-precond/src/lsmr.rs` (`LsmrStopReason`), `crates/within/src/solver.rs` (`Stop`, `Certificate`) |

## References

**Fong, D. C.-L. & Saunders, M. A.** (2011). *LSMR: An Iterative Algorithm for Sparse
Least-Squares Problems*. SIAM Journal on Scientific Computing, 33(5), 2950–2971.

**Paige, C. C. & Saunders, M. A.** (1982). *LSQR: An Algorithm for Sparse Linear Equations and
Sparse Least Squares*. ACM Transactions on Mathematical Software, 8(1), 43–71.

**Arridge, S. R., Betcke, M. M. & Harhanen, L.** (2014). *Iterated preconditioned LSQR method
for inverse problems on unstructured grids*. Inverse Problems, 30(7), 075009. Section 3.2 on
what the factorization-free method minimizes.

**Arioli, M.** (2013). *Generalized Golub–Kahan Bidiagonalization and Stopping Criteria*. SIAM
Journal on Matrix Analysis and Applications, 34(2), 593–623. Error-based stopping criteria for
the weighted bidiagonalization.
