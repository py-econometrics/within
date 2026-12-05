"""Summarize q2.log: heap live bytes added by each group of phases, the solve's transient and the peaks (MB)."""

import re
import sys

GROUPS = [
    ("input", ("read",)),
    ("Schwarz", ("within schwarz build",)),
    ("spike system", ("spike system",)),
    ("build state", ("θmax", "components", "member lists", "hubs", "windows", "local spectral test", "global columns")),
    ("Z, SZ", ("Z, SZ",)),
    ("S₀", ("S₀:",)),
    ("factor", ("LDLᵀ of S₀",)),
]

rows = []
cur = None
for line in open(sys.argv[1]):
    if line.startswith("#####"):
        cur = {"name": " ".join(line.split()[1:3]), "phases": []}
        rows.append(cur)
    elif line.startswith("HEAP"):
        label = line[5 : line.index(": live")]
        live, phase, proc = map(float, re.findall(r"([\d.]+) MB", line))
        cur["phases"].append((label, live, phase, proc))
    elif "maximum resident" in line:
        cur["rss"] = int(line.split()[0]) / 1e6
    elif line.startswith("RESULT"):
        cur["its"] = re.search(r"within-lsmr (\d+)", line).group(1)

hdr = ["run", "its"] + [g for g, _ in GROUPS] + ["solve transient", "build peak", "process peak", "RSS"]
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
for r in rows:
    added = {g: 0.0 for g, _ in GROUPS}
    prev = 0.0
    build_peak = 0.0
    solve_tr = 0.0
    for label, live, phase, proc in r["phases"]:
        if label == "solve":
            solve_tr = phase - prev
        else:
            build_peak = max(build_peak, phase)
            for g, keys in GROUPS:
                if any(label.startswith(k) for k in keys):
                    added[g] += live - prev
        prev = live
    proc = r["phases"][-1][3]
    cells = [r["name"], r.get("its", "?")] + [f"{added[g]:.1f}" for g, _ in GROUPS]
    cells += [f"{solve_tr:.1f}", f"{build_peak:.1f}", f"{proc:.1f}", f"{r.get('rss', 0):.0f}"]
    print("| " + " | ".join(cells) + " |")
