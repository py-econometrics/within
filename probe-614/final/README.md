# probe-614/final

Final candidate: `PROBE_BASIS=extra PROBE_EXTRA_SWAP=1` (raw slope-pair blocks replace main's orthogonal ones) with a scaling budget of 16, against the baseline (same binary f4e6d713 with approx-chol main 359dcee7, `PROBE_BASIS` unset). Release wheel, 8 threads, tol 1e-8, maxiter 20,000, every timed run under numfaber's `scripts/bench.py` lock; rotated interleaved rounds, 5 below 4M rows and 3 at 4M+.

- `final.sh` → `final.jsonl`, `final_summary.txt` (`summ.py`), `final_threads.txt` (1 / 4 / 8 threads). `run_warn.py` wraps `run_one.py` and counts build warnings.
- `nocoarse.sh`, `nc_sorted.sh` → `nocoarse.jsonl`: both builds with #607's rigid rung off (`PROBE_COARSE=off`).
- `sweep.sh` → `sweep_k.jsonl`: one global `ScalingConfig.max_iterations` for every block (`run_one_k.py`, `PROBE_SCALING_ALL=k`), k = 4 … 2048, against the split (`cur`: main's blocks 2048, raw blocks 16).
- `last.sh` → `last606.jsonl` (#606's 19 panels, global 16 vs 2048, 3 rounds; HMDA ran unweighted, its weights are stored as `weights`), `last_big.jsonl` (10M / 20M, global 16 vs split).
- `attr.py`: per-block factor steps and RSS by phase, for the peak attribution.
- `make_panels.py`: the two-covariate panels (`near_two`: worker [year, tenure], firm [year + ε, tenure + ε]; `near_multi`).
- `drive.sh` → `smoke.jsonl`, `sweep.jsonl`, `bench.jsonl`: raw blocks added on top at budgets 16 / 32 / 64 / 256 vs 2048; `final_add_partial.jsonl` the stopped add-on-top round.
