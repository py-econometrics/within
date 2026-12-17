# inflight#91 prototype results

Against within main 6e38d547, on a shared 12-core M-series Mac (each run logs the load).

| table | what it answers |
|---|---|
| [hard.md](hard.md) | 18 hard-case panels × batch/single × 1/4 threads: checksums at none, warn, info, debug, trace equal main's |
| [summary.md](summary.md) | final gates, base vs each arm, ratio and verdict per phase (1M × 5 rounds, 10M × 3 rounds, interleaved); `gates-1m/`, `gates-10m/` hold the runs; `first/`, `second/` the runs before the setup fixes |
| [stops/table.md](stops/table.md) | Rust stop latency: a flag raised at a uniform random point of the call, 40 stops per config |
| [python/table.md](python/table.md) | Python stop latency, `timeout=` and SIGINT, 20 each, 10M rows, 1 and 8 columns, 1 and 4 threads |
| [python/info_bars.tty](python/info_bars.tty) | a terminal's view of an 8-column batch at INFO: lines above, the tqdm bar below |

Scripts: `gates.sh` and `gates.py` (the campaign), `summary.py`, `hard.py`, `stops.py` and `stops_table.py`, `python/stops.py` and `python/table.py`; the harness is `../harness` (`harness-91`), the hard panels come from `../hard/hard_cases.py`.
