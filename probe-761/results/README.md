# within#761 prototype results

Main 4050b0cd against this branch, inflight 0.9.3, on a shared 12-core M-series Mac; each run logs its load. The machine was busy throughout (load 11–55), so the 4-thread times are rough; the instruction counts are not affected.

| file | what it answers |
|---|---|
| [hard.md](hard.md) | 18 hard panels × batch and single × two preconditioners × 1 and 4 threads × unheard, Warn, Info, Debug and Trace: 720 comparisons with main, all bit-identical |
| [speed.md](speed.md) | per phase, main against the prototype: instructions, wall time, peak |
| [stops-final.md](stops-final.md) | Rust, 10M rows: a stop raised at 40 random times per configuration |
| [stops-between.md](stops-between.md) | the same (8 columns, 30 times) with checks only between products; `stops-inside.jsonl`: with checks inside the products but not in the vector passes |
| [gaps.md](gaps.md) | the longest stretches without a check, one thread |
| [py-speed.md](py-speed.md) | Python, 1M rows, main against the prototype unheard, at Info, with bars and at Debug |
| [py-stops.md](py-stops.md) | Python, 10M rows: `timeout=` and Ctrl-C at 20 random times each |
| [bars-info.txt](bars-info.txt) | what a terminal shows of 12 columns solved together, at Info |

`between-*.jsonl` are the speed runs of the build with checks only between products.

Scripts: `../hard.py`, `../gates.py` with `../summary.py`, `../stops.py`, `../py_time.py` with `../py_summary.py`, `../py_stops.py`, `../py_bars.py` under `../terminal.py`. The harness is `../harness`, built with `--features proto` here and without it against main. The hard panels are those of `prototype/91-log`'s `probe-91/hard`.

## The time of each part, over a `Control`

Added after the rest: results carry no times; a caller's `Control` collects them. Against main; load 16–22 from other work.

| file | what it answers |
|---|---|
| [breakdown.md](breakdown.md) | Rust, one-shot calls: where a call's time goes, summed per name and as time at least one scope ran. Measured on 852b579e, whose results still carried the `time_*` fields its lines compare with |
| [timings-hard.md](timings-hard.md) | the 720 comparisons with main again, all bit-identical |
| [timings-speed.md](timings-speed.md) | Rust, 1M rows, per phase, main against this build unheard and at Debug |
| [py-timings.md](py-timings.md) | Python, 1M rows: main, and this build without (*none*) and with a `Control` |
| [py-calls.md](py-calls.md) | Python, 1000 to 30,000 rows, one thread, the same and a `Control(history=True)`: instructions per call and the fastest call. Measured with the history below; the rows above are from cd24fe0d |
| [py-small-log.md](py-small-log.md) | Python, the same sizes: the fastest call with no log, at Info and at Debug (`../py_small_log.py`) |

Scripts: `../breakdown`, `../py_calls.py` with `../py_calls_summary.py`.

## Each column's iterations, over a `Control(history=True)`

| file | what it answers |
|---|---|
| [history-hard.md](history-hard.md) | the 720 comparisons with main, with the event of each iteration in the solver, all bit-identical |
| [py-history.md](py-history.md) | Python, 1M rows: main, and this build without a `Control`, with one, and with one that keeps a history; load 10-14 |

Script: `../py_time.py` with `../py_history_summary.py`.
