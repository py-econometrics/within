"""summary.py <gates.jsonl>: medians per phase, each arm against main, with the runs' range."""

import json
import sys
from collections import defaultdict
from statistics import median

runs = defaultdict(lambda: defaultdict(list))
for line in open(sys.argv[1]):
    r = json.loads(line)
    runs[r["case"], r["threads"]][r["arm"]].append(r)

print(
    "| case | threads | arm | runs | load | total s | setup s | solve s | instructions | peak MB | results |"
)
print("|" + "---|" * 11)
for (case, threads), arms in runs.items():

    def total(r, key):
        return sum(p[key] for p in r["phases"].values())

    def of(arm, f):
        return median(f(r) for r in arms[arm])

    def cell(arm, f, digits=3, spread=True):
        v = [f(r) for r in arms[arm]]
        text = f"{median(v):.{digits}f}"
        if spread:
            text += f" [{min(v):.{digits}f}–{max(v):.{digits}f}]"
        if arm != "main":
            text += f" ({(median(v) / of('main', f) - 1) * 100:+.1f}%)"
        return text

    sums = {r["checksum"] for r in arms["main"]}
    for arm, rs in arms.items():
        same = (
            ""
            if arm == "main"
            else (
                "same"
                if {r["checksum"] for r in rs} == sums and len(sums) == 1
                else "DIFFERS"
            )
        )
        load = [r["load"] for r in rs]
        print(
            "| "
            + " | ".join(
                [
                    case,
                    str(threads),
                    arm,
                    str(len(rs)),
                    f"{min(load):.0f}–{max(load):.0f}",
                    cell(arm, lambda r: total(r, "wall_s")),
                    cell(arm, lambda r: r["phases"]["setup"]["wall_s"]),
                    cell(arm, lambda r: r["phases"]["solve"]["wall_s"]),
                    cell(arm, lambda r: total(r, "instructions") / 1e9, 3, False),
                    cell(
                        arm,
                        lambda r: max(p["peak_bytes"] for p in r["phases"].values())
                        / 1e6,
                        1,
                        False,
                    ),
                    same,
                ]
            )
            + " |"
        )
