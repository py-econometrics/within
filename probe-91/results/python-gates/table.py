"""Per workload and arm against main: median wall, setup and solve ratios with a verdict (slower where
the arm's range lies above main's), peak RSS, and whether every checksum equals main's."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

runs = defaultdict(list)
for line in (
    Path(sys.argv[1] if len(sys.argv) > 1 else "runs.jsonl").read_text().splitlines()
):
    r = json.loads(line)
    runs[(r["workload"], r["arm"])].append(r)


def value(r, key):
    # A batch states its setup and solve times once per column, all the same call's.
    v = r[key]
    return max(v) if isinstance(v, list) else v


def cell(b, c, key):
    bv, cv = [value(r, key) for r in b], [value(r, key) for r in c]
    verdict = (
        "slower" if min(cv) > max(bv) else ("faster" if max(cv) < min(bv) else "spread")
    )
    return f"{statistics.median(cv) / statistics.median(bv):.3f} {verdict}"


print(
    "| workload | arm | runs | checksum | call | setup | solve | peak MB (main) | load |"
)
print("|---|---|---|---|---|---|---|---|---|")
for workload in sorted({w for w, _ in runs}):
    b = runs[(workload, "base")]
    for arm in ["warn", "info", "debug", "bars", "bars-warm", "trace"]:
        if (workload, arm) not in runs:
            continue
        c = runs[(workload, arm)]
        same = (
            "same"
            if {r["checksum"] for r in b + c} == {b[0]["checksum"]}
            else "DIFFERS"
        )
        peak = f"{statistics.median(r['peak_mb'] for r in c):.0f} ({statistics.median(r['peak_mb'] for r in b):.0f})"
        load = f"{min(r['load'] for r in c):.1f}–{max(r['load'] for r in c):.1f}"
        cells = " | ".join(cell(b, c, k) for k in ("wall_s", "setup_s", "solve_s"))
        print(f"| {workload} | {arm} | {len(c)} | {same} | {cells} | {peak} | {load} |")
