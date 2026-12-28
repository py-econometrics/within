"""py_calls_summary.py <py-calls.jsonl>: per call, the runs' median instructions and fastest call."""

import json
import sys
from collections import defaultdict
from statistics import median

runs = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    runs[r["rows"], r["columns"]][r["arm"]].append(r)
ARMS = ("base", "none", "control", "history")
print(
    "| rows | columns | call | main k instr. | no control | with one | with a history | "
    "fastest µs: main | no control | with one | with a history |"
)
print("|" + "---|" * 11)
for (rows, columns), arms in runs.items():
    for call in ("solver", "oneshot"):
        k = [median(r[call]["instructions"] for r in arms[a]) / 1e3 for a in ARMS]
        us = [min(r[call]["fastest_us"] for r in arms[a]) for a in ARMS]
        more = [f"{v:.0f} ({(v / k[0] - 1) * 100:+.1f}%)" for v in k[1:]]
        print(
            f"| {rows} | {columns} | {call} | {k[0]:.0f} | {' | '.join(more)} | "
            f"{' | '.join(f'{v:.1f}' for v in us)} |"
        )
