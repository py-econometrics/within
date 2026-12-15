# Probe for aai-institute/inflight#62 (prototype only, never merged)

- `stop-probe/`: safe points that check one process-wide inflight token behind a latch, trace when asked, and stop by unwinding.
- within: points at within#563's places (phase bounds, each domain, each LSMR iteration) plus inner points (column energies per 4096 levels, LSMR start and audits, fit steps).
- approx-chol: `approx-chol-points.patch` on approx-chol main 3c29c7d2, built from `/tmp/p62/acp`. Base: within main 6317ccac with `within-deps.patch` (inflight 0.6, approx-chol main at `/tmp/p62/ac`).
- `harness/`: `time` (phases, instructions, peak, checksum), `trace` (stretches between points), `stop` (raise at an instant, time to return).
- `stops.py` + `latency/run.sh`: the latency campaign; `latency_table.py` its table. `overhead.py`: main against the points, interleaved; `overhead/{flag,pair}/table.md` from `scripts/compare.py`.
- `python_stop.py`: within-py's one-shot `solve` under Ctrl-C and `timeout=`; `python/table.md`.
