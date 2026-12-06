# #668 Q3: defaults over 250k–32M, flat fill first

Priority (from the issue's owner): keep fill flat per observation; let iterations grow where the
problem is hard. Kyng & Zhang (2017, arXiv:1705.02944, Thm. 1.1/3.2) are the reason. If 2-commodity
Laplacians could be solved in Õ(sᵃ) with cost growing only in log κ, every system with polynomially
bounded integer entries could be. The convergence contract (§3) places within's slope designs
(weighted) in that hard class, and its unweighted and 3+-factor designs in the open class. No
linear-fill setup can promise flat iterations there. C2 grants those classes growth up to the
Jacobi reference; C3 grants no class growing fill.

within's LSMR (tol 1e-8, certified stop), spike coarse space on within's Schwarz, one run per
size. Logs: `q3b.log` (τ and hub cap at 16M/32M), `q3c.log` (island cap, hub threshold, strength
threshold, spectrum at 1M/4M), `q3d.log` (the candidate ladder), `q3e.log` (factor ordering).

## Candidate

Islands whole (τ = ∞), windows τ 1e-2, island cap 64, strength θ 0.5, hub threshold 8× mean,
hub cap ⌈√n_obs / 4⌉ (125 / 250 / 500 / 1000 / 1415), AMD on S₀.

| cell | its 250k / 1M / 4M / 16M / 32M | C2 | factor values/obs | coarse build µs/obs | RSS B/obs |
|---|---|---|---|---|---|
| mob 0.001 ns | 1 / 1 / 1 / 2 / 1 | polylog | 0.24 / 0.26 / 0.27 / 0.25 / 0.26 | 0.38 → 0.49 | 276 → 232 |
| mob 0.001 et | 1 / 1 / 1 / 2 / 1 | polylog | 0.02 flat | 0.30 → 0.37 | 212 → 194 |
| mob 0.05 ns | 56 / 65 / 168 / 203 / 142 | Jacobi (k_J 4M: 9,577) | 0.27 / 0.30 / 0.31 / 0.36 / **0.48** | 0.46 → 0.63 | 283 → 242 |
| mob 0.05 et | 65 / 57 / 81 / 93 / 122 | Jacobi (k_J 4M: 678) | 0.17 / 0.19 / 0.17 / 0.22 / 0.27 | 0.42 → 0.56 | 251 → 234 |
| sorted 1e4 ns | 168 / 202 / 224 / 252 / – | polylog (allows 269) | 0.025 → 0.008 | 0.48 → 1.01 | 581 → 735 |
| sorted 1e4 et | 26 / 28 / 29 / 30 / – | polylog | 0.009 → 0.002 | 0.44 → 0.90 | 395 → 490 |

Against the previous candidate (windows τ 0.1, hub cap 256) on mob 0.05 ns: factor 0.43 / 2.66 /
1.94 / 7.55 values/obs at 1M–32M became 0.30 / 0.31 / 0.36 / 0.48. Iterations rose 36 → 65 at 1M
and 132 → 142 at 32M. At 32M the run takes 80 s in total, against 126 s for τ 0.1 with hub cap 1024.

## What set each constant

- **Windows τ 1e-2.** At 16M/32M the window block of S₀'s factor holds 1.7–2.0 values per column
  at τ 1e-2, and 15–47 at τ 0.1 (`FILLSPLIT`). τ 0.03 sits between: 175 / 131 its, 0.41 / 0.56
  values/obs.
- **Hub cap ⌈√n_obs/4⌉.** With a fixed 256, mob 0.001 at 32M needs 19 / 23 its: it has 424 hubs
  and the cap cut its separators. With 4096, mob 0.05 ns reaches 0.48 values/obs at 32M. √n keeps
  the dense hub block at or below n_obs/32 values.
- **Hub threshold 8×.** 16× gives the same iterations on mob 0.05 (`q3c`, 10–18% fewer columns) and
  on sorted at 250k (168 → 173, 26 → 26), but it costs mob 0.001 at 32M 1 → 55 / 52 its (`q3d`, `flat_hubf16`). 4× adds
  columns and saves no iterations.
- **Island cap 64.** 256 and 1024 change nothing at 1M; at 4M ns they give 169 → 151 its for +20% build.
- **θ 0.5.** 0.25 costs +40–90% iterations and 3–4× the build.

## Why mob 0.05 grows: the spectrum

Lanczos on the preconditioned operator (300 steps, `KAPPA`): 5 Ritz values below 1e-2·θmax at
1M, 17 at 4M. Three of the 4M ones are isolated, at 8.7e-8, 7.6e-7 and 8.1e-6. The giant
component of the strength graph grows from 11.8k to 55.2k levels. These are modes across it,
wider than a window of 128 levels. Catching them takes another coarse level or larger windows,
which means fill. LSMR pays a few iterations per outlier instead.

## The one break: mob 0.05 ns at 32M, C3

0.48 values/obs is 1.64× the 1M value; C3 allows 1.45× over 1M→32M (1.78× against 1.70× from
250k). The window block stays at 2.0/col and the border's S₀ entries stay at 0.26/obs. What grows
is the hub count, 14 / 44 / 150 / 342 / 772, faster than n. With it grow the dense hub block and
the border rows' fill. The extra hubs buy nothing there: cap 256 gave 146 its at 32M, against 142.

Ordering the hub columns last (`BORDERLAST=1`, `q3e`) cuts it to 0.44 (1.63× from 250k, inside).
On the sorted cells it raises the fill 10–30× (0.015 → 0.154 at 1M), so it is no default.
A hub rule that keeps only separators (a hub touching ≥ 2 islands or windows) would keep mob 0.001's
424 and drop mob 0.05's useless ones. It is not measured; it goes to the landing.

## Learned on the way

- On sorted ns the coarse space halves the solve (1M: 510 → 201 its, 6.5 → 4.0 s total, Q1); on
  sorted et it adds nothing (28 → 28 its, +0.5 s build). Q4's stall rule decides whether sorted et
  builds it.
- The coarse build per observation doubles from 250k to 16M on both sorted cells (0.48 → 1.01 and
  0.44 → 0.90 µs/obs), a C3 time break. Its work is linear: S·Z's hub columns scan 12.2 → 12.8
  observations per observation, condensed 1.15 → 0.31, and the strength graph scans 6.4 → 7.1
  entries per observation (`q3_sz_diag.txt`). The time per unit of work grows, and within's own Schwarz build on the same cells
  grows alike (0.52 → 1.53 µs/obs on ns, 0.27 → 0.69 on et), as does θmax (12 Schwarz applies,
  0.12 → 0.22). On the mobility cells none of them grows. The cause is in main: approx-chol's
  factor of the firm-side complements (workers eliminated), one giant component per pair factored on
  one thread, whose cost per firm grows 5.7× over 64× (input degree ×1.6 from the generator, pivot
  degree ×1.66 ∝ log n, time per unit ×2.15). Per-phase probe: `schwarz-sorted/`. The one spike-side saving: the hub S·Z
  pass rescans each worker once per hub unit column; a pass per worker would cut that work by
  a constant factor.
- Heap and RSS per observation fall with n on the mobility cells; the solve's LSMR vectors set
  the peak there (Q2).

## Corrections (audit of #668, after Q6)

- The hub count grows slower than n (14 → 772 over 128×). The 32M break on mob 0.05 ns is fill
  created while factoring the border (0.02 → 0.14 values/obs from 16M to 32M), from the long tail of
  low-reach hubs; the hubs' S₀ couplings stay at 0.25–0.26/obs (`q6d/`). No hub cap binds on mob
  0.05 (772 levels against ⌈√n/4⌉ = 1,415 at 32M); cap 4096 gives the same factor.
- Each hub level adds 2 columns on these cells, so ⌈√n/4⌉ bounds the dense hub block by n/8.
- Cap 256 on mob 0.001 at 32M: 19 / 23 iterations were at τ 0.1; at τ 1e-2 it is 42 / 46.
- 80 s against 126 s at 32M paired τ 1e-2 with τ 0.1 at cap 1024; at the same cap 256 τ 0.1 took 148 s.
- θ 0.25: +36–89% iterations, 2.4–4.1× build. Hub-last order: sorted ns fill 10–33×.
- approx-chol's 5.7×: input degree ×1.6, pivot degree relative to input ×1.66, time per unit
  ×2.15 (fill per vertex grows ×2.9 but is not a factor of it). It explains within's Schwarz build,
  not the spike's graph and S·Z phases.
- The separator rule (measured in Q6, `q6c.log`) keeps every hub on mob 0.05. Q6 replaces the cap
  with hubs in reach order under a factor-fill cap of 0.30 values/obs.
