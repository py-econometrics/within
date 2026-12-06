# #668 Q6: is the windows' test the natural one, and its fill control?

**Answer.** The windows' test is the natural one for within's fixed one-level. Fill control
belongs on the hubs, not the windows. Keep hubs in reach order while the coarse factor's fill
stays within 0.30 values per observation. That replaces Q3's hub cap ⌈√n/4⌉ and fixes Q3's one
C3 break (mobility 0.05 ns at 32M, 0.48 per observation) without losing iterations anywhere.

One run each, within's LSMR, Q3 settings unless named. Logs: `q6.log` (pencils), `q6b.log` (one
fill budget, stopped before m05 32M), `q6c.log` (separator hubs), `q6d/` (hub degree, fill split,
fixed hub counts), `q6e.log` (the rule).

## 1. Pencil

The GenEO construction for normal equations (Al Daas, Jolivet & Scott 2022) needs the
one-level to solve on the same windows. within's one-level is Schwarz on its own subdomains. Cut
to our windows, GenEO keeps 10–20× the columns, its factor holds 5.7 values per observation at
4M, and it iterates like the coarse space without windows: m05 ns 1,226 / 2,014 iterations at
1M / 4M, against 1,506 / 2,809 without windows, 2,509 / 3,763 for Schwarz alone and 65 / 168 with
ours (corrected). Our pencil, the window block of S against within's
Schwarz cut to the window, approximates the low end of M⁻¹S for the one-level we actually run.
So τ ≈ 1/(target deflated κ), and a τ relative to θmax is the natural form.

## 2. Where the fill grows

| m05 ns, Q3 defaults | 4M | 16M | 32M |
|---|---|---|---|
| window and island block, factored (per obs) | 0.04 | 0.04 | 0.04 |
| the hubs' couplings in S₀ (per obs) | 0.25 | 0.26 | 0.26 |
| fill created while factoring, hubs and rigid last (per obs) | – | 0.02 | **0.14** |
| hub levels, of which the first 16 carry ~85% of the couplings | 150 | 342 | 772 |

The windows don't drive fill, so a budget on window columns barely changes anything (fixed τ
against a column budget: within a few percent on fill and iterations). The growth is fill
created while factoring, from the long tail of hubs with low reach. Each one splits off small
islands that hang on the hubs. Their fill in the factor far exceeds their couplings in S₀, so
counting couplings can't predict it. Q3's cap ⌈√n/4⌉ never binds on mobility 0.05.

## 3. Rules tried for the hubs

| m05 ns 32M / m001 ns 32M | iterations | fill per obs | build |
|---|---|---|---|
| Q3 (all 772 / 424 hub levels) | 142 / **1** | **0.48** / 0.26 | 20 s / 16 s |
| one fill budget 0.30, every column ranked by a local spectral score | – / 24 | – / 0.05 | – / 319 s |
| separator hubs (≥ 2 components of the hub-removed graph) | 142 / 10 | 0.48 / 0.26 | 20 s / 16 s |
| top 16 hub levels | 230 / 93 | 0.19 / 0.24 | |
| top 64 | 147 / 88 | 0.23 / 0.25 | |
| top 128 | 146 / 82 | 0.25 / 0.25 | |
| top 256 | 146 / 46 | 0.32 / 0.26 | |
| no hubs | 1276 / 209 | 0.05 / 0.03 | |
| **reach order, factor fill ≤ 0.30/obs** | **146 / 1** | **0.25 / 0.25** | 19 s / 15 s |

- **The local spectral score drops the hubs that glue islands** (m001 4/9/15/24 iterations at
  1M–32M against 1–2), and in this harness scoring every hub makes the build 10–65× slower.
- **The separator test can't discriminate.** On mobility 0.05 every hub touches the giant
  component plus some fragment, so it keeps all of them.
- **No hub count fits both cells.** Mobility 0.001 needs all ~424 hub levels at 32M, and they are
  cheap. Mobility 0.05 needs ~64–128, and the rest double the fill for 3% fewer iterations.

## 4. The rule: hubs in reach order under a factor-fill cap

| cell | 1M | 4M | 16M | 32M |
|---|---|---|---|---|
| m05 ns: hub levels kept, its (Q3), fill | all, 65 (65), 0.30 | 128, 169 (168), 0.29 | 128, 203 (203), 0.27 | 128, 146 (142), 0.25 |
| m05 et | all, 57 (57), 0.18 | all, 81 (81), 0.17 | all, 93 (93), 0.22 | all, 122 (122), 0.27 |
| m001 ns | all, 1 (1), 0.26 | all, 1 (1), 0.27 | all, 2 (2), 0.25 | all, 1 (1), 0.25 |
| m001 et | all, 1 (1), 0.02 | all, 1 (1), 0.02 | all, 2 (2), 0.02 | all, 1 (1), 0.02 |
| sorted ns | all, 201 (202), 0.02 | all, 235 (224), 0.02 | all, 244 (252), 0.09 | – |
| sorted et | all, 28 (28), 0.01 | all, 29 (29), 0.01 | all, 30 (30), 0.02 | – |

- **Fill is at most 0.30 per observation by construction.** Iterations are within 5% of Q3 on
  every cell, and better on sorted ns at 16M, where Q3's cap binds and this rule keeps all 6436
  hub units (peak 12.0 GB against 11.8 GB). There its fill grows 0.015 → 0.019 → 0.092 values/obs
  from 1M to 16M (Q3: 0.015 → 0.008), still under the cap; 4M takes 235 iterations against 224.
- **m05 et climbs to 0.27 at 32M with every hub.** Beyond 32M the cap starts to bind there too;
  that is the point of it.
- **Hard cases (37): 32 certify, 5 return a zero right-hand side.** k13 135–141 iterations, near-shared tight 89–103,
  duplicate columns 92–141. Weighted spread takes 1476–1502 against 1156–1423 with Q3's settings (Q4's coarse-from-the-start
  arm, `q4c.log`): on these
  20k-row problems 16 hubs already reach 0.39 per observation, so the cap drops every hub. A
  landing should give the cap a floor for small problems (an absolute minimum, or the declared
  factor budget `L ≤ n_obs`).

## Shortcuts the prototype takes

- **The cut is found by doubling** (16, 32, 64, … hub levels), each prefix built to its factor
  and stopped: 58–398 s at 16–32M on top of a 6–19 s build (corrected). A landing needs the fill of each
  prefix without rebuilding, e.g. adding hubs back to the components in reverse reach order and
  updating a symbolic count.
- **The cut lands on powers of two;** the exact largest prefix lies between them.
- **0.30 is set on these panels.** It is Q3's own fill on m05 ns at 1M–4M (0.30–0.31), before
  the break.
