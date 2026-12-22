# Measurements behind docs/convergence_contract.md

Each script runs from the repository root's pixi environment (`pixi run python …`) against the
installed extension.

- `run_one.py <design> <spec> <n_obs> <precond> <tol> <maxiter>`: one solve of an `akm_slopes`
  panel (seed 42), printed as one JSON line. `EPS=…` overrides the near-shared ε.
- `drive.sh`, `drive2.sh`, `drive3.sh`: the three campaigns, each run with peak RSS. They write
  `results.jsonl`, `results2.jsonl` and `results3.jsonl`.
- `campaign_ladders.py`: the C2 and C3 verdicts on the campaign's n-ladders and ε-ladder.
- `classify.py all.jsonl`: the same rules on the ladders collected from the issues and the patch
  spike. Its argument supplies the Jacobi reference.
- `kz_embed.py`: numerical check of the Kyng–Zhang embedding (§3.1).
- `dump_defl.py`: writes `akm_slopes` panels in the deflation bench's format for
  `deflation_benchmark` (`crates/within/src/system/deflation/tests.rs`). `rerun.txt` holds its
  output for the 4c2669d8 map and the a82fbfd5 map (`DEFL_LEVELS=lib`), `rerun_jacobi.txt` the
  same test with `config(false)` returning `PreconditionerConfig::Diagonal` (a temporary edit,
  not committed). All at `DEFL_MAXIT=20000 DEFL_MLSMR=0`. `rerun_1m_60k.txt` repeats the 1M
  Jacobi and Schwarz references at `DEFL_MAXIT=60000`, where both had been censored.
- `dump_spike.py`, `drive_spike.sh`: the patch spike (`proto/patch-coarse-space`, generic binary,
  `FILLSPLIT=1 ONE=schwarz COARSE=patch`) on run_one.py's cases. `drive_spike.sh <spike worktree>
  <panel dir> <log>`; the log is `spike.log`.
- `all.jsonl`: the campaign's runs in one file, the input for `classify.py`.
- `spike.log`: the spike with its own live rule; `spike_liverel.log`: with the per-column rule,
  a probe added to `src/bin/generic.rs` after `s.live` is set (`spike_liverel.patch`; `LIVEREL=<r>`: live when the Schur
  diagonal exceeds `r` times the column's squared norm; not committed on the spike branch).
- `setup_rounds.jsonl`: three setup-only runs (`maxiter 1`) per size on the sorted cells and a
  control, for the setup-time spread.
- `drive4.sh`: within's rungs on weighted ladders and past 4M (`results4.jsonl`). Stopped early,
  when the work turned to the patch space; its partial rows are in §6.2.
- `spike_weights.patch`: the probe on the spike's `src/bin/generic.rs` behind every `spike_*` log
  from here on: observation weights (`weights.f64`, √w scaling, weighted centring of the
  eliminated term), the per-column live rule, and `WCHECK=1`, a projection idempotency check.
  `dump_spike.py` writes the weights when `WLAW=w2` (10^U(−1, 1)) or `w12` (10^U(−6, 6)) is set;
  `run_one.py` takes the same `WLAW`.
- `drive_patch.sh`: the patch space alone, weighted ladders then 16M and 32M. `ONE=schwarz`
  writes `spike_patch.log`, `ONE=levels` `spike_levels.log`. `spike_jacobi_ref.log`: the
  harness's references (`COARSE=none`) where the patch counts leave polylog.
- `hard_cases.py` (copied from `origin/prototype/660-batch-rhs`, `probe-649/`) writes
  `overlay/hard-cases.toml`'s panels. `run_hard.py <dir> <precond,...>` solves each column singly
  under within's rungs (`hard_results.jsonl`). `hard_to_spike.py` writes them in the spike's
  format: `spike_hard.log` (Schwarz config), `spike_hard_levels.log` (level blocks),
  `spike_hard_ref.log` (harness references).
