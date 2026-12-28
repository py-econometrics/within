"""py_history_summary.py <py_time.py's jsonl>: medians per arm, against main; [fastest-slowest]."""

import json
import sys
from collections import defaultdict
from statistics import median

runs = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    runs[r["columns"], r["threads"]][r["arm"]].append(r)
print("| columns | threads | arm | instructions | against main | wall s | bits |")
print("|" + "---|" * 7)
for (columns, threads), arms in runs.items():
    base = median(r["instructions"] for r in arms["main"])
    bits = {r["checksum"] for r in arms["main"]}
    for arm, rs in arms.items():
        n, w = median(r["instructions"] for r in rs), sorted(r["wall_s"] for r in rs)
        same = "same" if {r["checksum"] for r in rs} == bits else "DIFFERS"
        print(
            f"| {columns} | {threads} | {arm} | {n / 1e9:.3f} G | {(n / base - 1) * 100:+.1f}% | "
            f"{median(w):.3f} [{w[0]:.3f}-{w[-1]:.3f}] | {same} |"
        )
