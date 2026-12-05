"""Summarize q1.log: per cell and arm, iterations and the median (min–max) of each time and the peak."""

import re
import statistics
import sys
from collections import defaultdict

ARMS = ["schwarz", "full", "isl0.1", "full_win0.1", "one0.1", "one0.03", "one0.01"]
CELLS = ["m001_ns", "m001_et", "m05_ns", "m05_et", "s1e4_ns", "s1e4_et"]

runs = defaultdict(list)
cur = None
for line in open(sys.argv[1]):
    if line.startswith("#####"):
        _, cell, arm, _, rnd = line.split()
        cur = {"cell": cell, "arm": arm, "round": int(rnd)}
    elif "within schwarz build" in line:
        cur["schwarz"] = float(re.search(r"\[\s*([\d.]+)s", line).group(1))
    elif line.startswith("RESULT"):
        m = re.search(r"within-lsmr (\d+) its, stop (\w+).*true rel ([\d.e+-]+)", line)
        cur["its"], cur["stop"], cur["true"] = int(m.group(1)), m.group(2), float(m.group(3))
        cur["cols"] = int(re.search(r"coarse (\d+)", line).group(1)) if "coarse" in line else 0
        cur["solve"] = float(re.search(r"\(solve ([\d.]+)s\)", line).group(1))
        cur["build"] = float(re.search(r"\)\s+build ([\d.]+)s", line).group(1))
        cur["total"] = float(re.search(r"total ([\d.]+)s", line).group(1))
    elif "maximum resident" in line:
        cur["rss"] = int(line.split()[0]) / 1e6
        runs[(cur["cell"], cur["arm"])].append(cur)
    elif "panicked" in line or "error" in line:
        print("FAILED:", cur, line.strip())


def med(xs):
    return statistics.median(xs), min(xs), max(xs)


print(
    "| cell | arm | cols | its | stop, true rel | coarse build s | solve s | total s | per RHS, batch of 8 | peak MB |"
)
print("|---|---|---|---|---|---|---|---|---|---|")
for cell in CELLS:
    for arm in ARMS:
        rs = runs.get((cell, arm), [])
        if not rs:
            continue
        its = sorted({r["its"] for r in rs})
        coarse = [r["build"] for r in rs] if arm != "schwarz" else [0.0]
        sch = [r["schwarz"] for r in rs]
        solve = [r["solve"] for r in rs]
        # total = Schwarz build + coarse build + solve (the spike's own system build left out)
        tot = [r["schwarz"] + (r["build"] if arm != "schwarz" else 0.0) + r["solve"] for r in rs]
        batch = [(r["schwarz"] + (r["build"] if arm != "schwarz" else 0.0)) / 8 + r["solve"] for r in rs]
        rss = [r["rss"] for r in rs]
        f = lambda t: "%.2f (%.2f–%.2f)" % med(t)
        print(
            f"| {cell} | {arm} | {rs[0]['cols']} | {'/'.join(map(str, its))} | "
            f"{rs[0]['stop'][:6]}, {max(r['true'] for r in rs):.0e} | "
            f"{'–' if arm == 'schwarz' else f(coarse)} | {f(solve)} | {f(tot)} | {f(batch)} | "
            f"{statistics.median(rss):.0f} | n={len(rs)}"
        )
