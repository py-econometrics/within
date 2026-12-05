"""Summarize q3.log over the size ladder: iterations against polylog growth (C2), and per-observation
build time, factor values and heap peak (C3). Heap peak leaves out the spike's own copy of the system."""

import math
import re
import statistics
import sys
from collections import defaultdict

runs = defaultdict(list)
cur = None
for line in open(sys.argv[1]):
    if line.startswith("#####"):
        _, panel, arm = line.split()
        m = re.match(r"(w2_)?(\w+?_\w+?)_(\d+)$", panel)
        cur = {"cell": (m.group(1) or "") + m.group(2), "n": int(m.group(3)), "arm": arm}
    elif line.startswith("HEAP within schwarz build"):
        cur["live_schwarz"] = float(re.search(r"live ([\d.]+)", line).group(1))
    elif "] within schwarz build" in line:
        cur["t_schwarz"] = float(re.search(r"\[\s*([\d.]+)s", line).group(1))
    elif line.startswith("HEAP spike system"):
        cur["dup"] = float(re.search(r"live ([\d.]+)", line).group(1)) - cur["live_schwarz"]
    elif line.startswith("HEAP solve"):
        cur["heap"] = float(re.search(r"process peak ([\d.]+)", line).group(1))
    elif re.search(r"\] hubs \d+", line):
        cur["hubs"] = int(re.search(r"hubs (\d+)", line).group(1))
    elif "LDLᵀ of S₀" in line:
        cur["factor"] = int(re.search(r"S₀: (\d+) values", line).group(1))
    elif line.startswith("RESULT"):
        m = re.search(r"within-lsmr (\d+) its, stop (\w+)", line)
        cur["its"], cur["stop"] = int(m.group(1)), m.group(2)
        cur["cols"] = int(re.search(r"coarse (\d+)", line).group(1))
        cur["build"] = float(re.search(r"\)\s+build ([\d.]+)s", line).group(1))
        cur["solve"] = float(re.search(r"\(solve ([\d.]+)s\)", line).group(1))
    elif "maximum resident" in line:
        cur["rss"] = int(line.split()[0]) / 1e6
        runs[(cur["cell"], cur["arm"], cur["n"])].append(cur)
    elif "panicked" in line or " error" in line:
        print("FAILED", cur, line.strip())

P = lambda n: math.log(n) ** 1.5
cells = sorted({(c, a) for c, a, _ in runs}, key=lambda x: (x[1], x[0]))
for cell, arm in cells:
    ns = sorted(n for c, a, n in runs if (c, a) == (cell, arm))
    print(f"\n### {cell} {arm}\n")
    print("| rows | its | C2 allows | stop | cols/obs | hubs | factor values/obs | Schwarz build µs/obs | coarse build µs/obs | solve s | heap B/obs | RSS B/obs | runs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    k1 = None
    for n in ns:
        rs = runs[(cell, arm, n)]
        its = sorted({r["its"] for r in rs})
        if k1 is None:
            k1, n1 = its[-1], n
        allow = k1 * P(n) / P(n1) * 1.04
        med = lambda key: statistics.median(r[key] for r in rs)
        heap = statistics.median(r["heap"] - r.get("dup", 0.0) for r in rs) * 1e6 / n
        flag = "" if its[-1] <= allow else " **over**"
        print(
            f"| {n/1e6:g}M | {'/'.join(map(str, its))}{flag} | {allow:.0f} | {rs[0]['stop'][:6]} | "
            f"{rs[0]['cols']/n:.4f} | {rs[0].get('hubs', '-')} | {rs[0].get('factor', 0)/n:.3f} | "
            f"{med('t_schwarz')*1e6/n:.3f} | {med('build')*1e6/n:.3f} | {med('solve'):.2f} | "
            f"{heap:.0f} | {med('rss')*1e6/n:.0f} | {len(rs)} |"
        )
