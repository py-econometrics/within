"""py_calls_summary.py <py-calls.jsonl>: per call, the runs' median instructions and fastest call."""

import json
import sys
from collections import defaultdict
from statistics import median

runs = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    runs[r["rows"], r["columns"]][r["arm"]].append(r)
print(
    "| rows | columns | call | main k instr. | prior | timings | timings − prior | "
    "fastest µs: main | prior | timings |"
)
print("|" + "---|" * 10)
for (rows, columns), arms in runs.items():
    for call in ("solver", "oneshot"):
        k = [
            median(r[call]["instructions"] for r in arms[a]) / 1e3
            for a in ("base", "new", "timings")
        ]
        us = [
            min(r[call]["fastest_us"] for r in arms[a])
            for a in ("base", "new", "timings")
        ]
        print(
            f"| {rows} | {columns} | {call} | {k[0]:.0f} | {k[1]:.0f} | {k[2]:.0f} | "
            f"{k[2] - k[1]:+.1f} ({(k[2] / k[1] - 1) * 100:+.1f}%) | "
            f"{us[0]:.1f} | {us[1]:.1f} | {us[2]:.1f} |"
        )
