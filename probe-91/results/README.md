# inflight#91 prototype results

Against within main 6e38d547, on a shared 12-core M-series Mac (each run logs the load).

| table | what it answers |
|---|---|
| [hard.md](hard.md) | 18 hard-case panels × batch/single × 1/4 threads: checksums at none, warn, info, debug, trace equal main's |
| [summary.md](summary.md) | final gates, base vs each arm, ratio and verdict per phase (1M × 5 rounds, 10M × 3 rounds, interleaved); `gates-1m/`, `gates-10m/` hold the runs; `first/`, `second/` the runs before the setup fixes |
| [stops/table.md](stops/table.md) | Rust stop latency: a flag raised at a uniform random point of the call, 40 stops per config |
| [python/table.md](python/table.md) | Python stop latency, `timeout=` and SIGINT, 20 each, 10M rows, 1 and 8 columns, 1 and 4 threads; `trace_` rows with Trace logged into a file |
| [python-gates/table.md](python-gates/table.md) | Python, main's within-py (WARNING) against the prototype at WARNING, INFO, DEBUG, Trace (a real handler into a file) and INFO with bars, 5 rounds interleaved; [warm.md](python-gates/warm.md) bars with tqdm already imported, 7 rounds |
| [python-gates/held.jsonl](python-gates/held.jsonl) | held worker output at Trace: a 256-column batch, 10,624 lines, peak and wall against WARNING |
| [python/single_bar.tty](python/single_bar.tty) | a single column's bar, its residual's way to `tol`, on a 36-iteration chain panel |
| [python/info_bars.tty](python/info_bars.tty) | a terminal's view of an 8-column batch at INFO: lines above, the tqdm bar below |

`round2-none.jsonl`: the second round's no-listener counts at 1M, equal to the first's.

Scripts: `gates.sh` and `gates.py` (the campaign), `summary.py`, `hard.py`, `stops.py` and `stops_table.py`, `python/stops.py` and `python/table.py`; the harness is `../harness` (`harness-91`), the hard panels come from `../hard/hard_cases.py`.
