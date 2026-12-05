# Patch coarse space: Rust spike

A standalone spike of a two-level preconditioner: within's Schwarz as the one-level map, deflated
by a coarse space Z of local "patch" columns plus global (rigid, hub) columns, in the balanced
(BNN) form `Z S₀⁻¹ Zᵀ + (I − Z S₀⁻¹ ZᵀS) M1 (I − S Z S₀⁻¹ Zᵀ)`, with S₀ = ZᵀSZ factored by a sparse
LDLᵀ. It uses only within's public API (`Solver::new(.., Schwarz ..)`, `preconditioner().apply`)
and does not touch the library.

Not part of the workspace (own `[workspace]`); build with
`cargo build --release` in this directory.

## Layout

- `src/main.rs`: AKM-only spike (workers with intercept + slope eliminated; firms with intercept +
  slope and years kept). Panels from `python/dump.py`.
- `src/bin/generic.rs`: generic spike, any terms with an intercept and at most one slope.
  `generic <panel dir>`; switches by environment, documented at the top of the file
  (`ONE` = levels | schwarz | coarse, `COARSE` = patch | none, thresholds).
- `python/`: the Python reference prototype (`sparse7.py`, the BENCH path), panel dumps
  (`dump.py` for AKM, `dump_gen.py` for the benchmark generators and AKM conversion) and the
  exploratory probes that preceded the spike.
- `scripts/`: the run scripts. They assume the original scratch layout: `spike/` (this crate),
  `panels/` (AKM dumps), `gpanels/` (generic panels), `dvenv/` (a Python env with within).
- `logs/`: the outputs the results below come from.

## Results at the start (AKM spike, generic spike)

- Parity with the Python prototype at 1M: identical LSMR counts.
- AKM scaling, iterations to 1e-8 (ns / et), coarse build excluding θmax (ns):
  1M 61/53 0.08 s; 3M 54/51 0.27 s; 10M 71/47 1.1 s; 30M 73/58 3.9 s; 100M 45/– 12.3 s
  (`logs/spike_scale.log`, `logs/spike_100m.log`). The sparse LDLᵀ removes the dense block wall.
- Generic Schwarz + patch against Schwarz alone over 17 benchmark designs (`logs/matrix2.log`):
  AKM ns 710 → 50, AKM et 206 → 42, smaller gains on realistic AKM, imbalanced 3FE, expander;
  three defects found (empty coarse space still mixing; strength-graph memory; quadratic cost of
  a giant eliminated level).

## Defects fixed, build scaling, spectrum (second session)

- Defects fixed (`logs/matrix3.log`): plain Schwarz when no local or condensed column survives;
  one accumulator per thread and only strong edges stored; the giant eliminated level handled
  (now by the member-list cap below). Schwarz + patch is never worse than Schwarz alone on the
  17 designs. Chain 2FE 14 → 1, hub k-FE 43 GB (killed) → 0.41 GB, 57 iterations.
- Strength graph (`logs/matrix5.log`, `logs/dense_scale.log`): components by one union-find
  pass over the eliminated levels; each eliminated level keeps a member list (moments, sorted by
  id), cut to its top `HCAP` (64) members by share when larger, so a pair through a level costs
  O(1). On a 3FE whose levels densify with N, the graph pass at 10M: 20 s → 1.1 s. Iterations
  identical on all designs.
- Global columns from their own support (`s_local`); supports above n/`BIGF` by the parallel
  full product; leaf length capped for the S·z pass (adaptive splitting had left the contiguous
  hub columns on one thread).
- AKM ns build now linear (`logs/akm_scale.log` and the reruns in the session): 1M 0.38 s,
  10M 4.0 s, 30M 12.8 s; iterations 50 / 65 / 50. Hub columns are ~40% of the build (10.8 obs
  scanned per obs) and pay for themselves: without hubs, 30M takes 87 iterations instead of 50.
- Measured and closed: windows gather 0.33–0.40 obs per obs (no ring duplication). Fill comes
  from the border (local block alone ~2 per column, 14–30 with it) but the factor is 0.5 s at
  30M, so bordering is deferred; so is a low-rank treatment of big eliminated levels.
- Local-solver mismatch (`logs/lsolver.log`, `SCHUR=exact SPLIT=8`): AKM's gain is unchanged
  (50 / 44 iterations), so its slow modes are global. On realistic AKM and imbalanced 3FE most of
  the gain was compensating the approximate local solver; on expander the patch turns into a loss
  (9 → 12) once Schwarz is accurate.
- Spectrum (`logs/kappa2.log`, `KAPPA=<steps>`: Lanczos on A M Aᵀ in observation space; the
  first version in the S inner product gave spurious negative values, the applied maps are
  symmetric to 1e-15 and positive): AKM 1M κ 909 → 167 (ns), 1389 → 118 (et); θ* rises ~5×
  but a band of small values (1e-2–4e-2) remains. Without the Schwarz + levels mix (`MIX=0`)
  the local test finds almost none of the right columns (κ 663 / 740, 98 / 111 iterations).

- Spectrum on the non-AKM designs (same log): the bulk is well conditioned (θ* 0.25–0.67 above
  the outliers, κ 2–13); iterations there come from a few isolated values, which LSMR resolves
  in a few steps, so κ is a poor summary. The mix helps with within's default (approximate)
  local solver (realistic AKM 16 → 15, expander 23 → 18, imbalanced 11 → 8 against `MIX=0`)
  and hurts with an exact one (8 → 10, 9 → 12, 6 → 7).
- Every non-AKM run, Schwarz alone included, shows 1–5 Ritz values at ~1e-13·θmax: directions
  in A's range that A M Aᵀ sends to (numerically) zero. LSMR converges regardless, so the right
  sides here do not excite them; not yet explained.

## Open

- Explain the ~1e-13 Ritz values (null directions of within's Schwarz inside S's range, or an
  artifact of the masking?).
- The mix as a per-design choice: on with an approximate local solver, off with an exact one?
- One pass for a hub's intercept and slope columns (≈2× on the hub share of the build).
- A port plan for within (where the patch lives, reusing within's design data).
