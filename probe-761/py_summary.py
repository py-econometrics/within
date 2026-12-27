"""py_summary.py <py-time.jsonl>: median wall per arm against main, with the runs' range."""

import json
import sys
from collections import defaultdict
from statistics import median

runs = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    runs[r["columns"], r["threads"]][r["arm"]].append(r)
print(
    "| columns | threads | arm | runs | load | wall s | against main | results |\n|"
    + "---|" * 8
)
for (columns, threads), arms in runs.items():
    base = median(r["wall_s"] for r in arms["main"])
    sums = {r["checksum"] for r in arms["main"]}
    for arm, rs in arms.items():
        wall, load = [r["wall_s"] for r in rs], [r["load"] for r in rs]
        same = (
            "same"
            if {r["checksum"] for r in rs} == sums and len(sums) == 1
            else "DIFFERS"
        )
        print(
            f"| {columns} | {threads} | {arm} | {len(wall)} | {min(load):.0f}–{max(load):.0f} | "
            f"{median(wall):.3f} [{min(wall):.3f}–{max(wall):.3f}] | {(median(wall) / base - 1) * 100:+.1f}% | {same} |"
        )
