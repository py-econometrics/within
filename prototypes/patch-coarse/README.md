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
