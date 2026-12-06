"""#668 setup at scale: tabulate scale_counters.log (work per observation by build step, 1M / 4M / 16M).

    python scale_counters.py <scale_counters.log>

Per panel and size: hubs, windows (count, mean / max levels), local test (columns, obs gathered per
obs), S·Z per family (columns, obs scanned per obs, thread-s), candidates and kept, nnz(Z) and nnz(SZ)
per obs, the budget search's seconds, kept S0 nonzeros per obs, symbolic against numeric fill, and the
lap seconds of the steps. Growth columns: 16M over 1M of each per-obs work count (1.0 = linear).
"""

import re
import sys

runs = {}
cur = None
for line in open(sys.argv[1]):
    m = re.match(r"##### (\S+) (\d+)", line)
    if m:
        cur = runs.setdefault((m[1], int(m[2])), {"lap": {}})
        continue
    if cur is None:
        continue
    r = cur
    if m := re.match(r"N (\d+)", line):
        r["nobs"] = int(m[1])
    if m := re.search(r"\] (.+?)(:|$| \d)", line):
        lap = re.match(r"\s*\[\s*([\d.]+)s", line)
        if lap:
            key = line.split("] ", 1)[1].split(":")[0].split(" (")[0][:28].strip()
            r["lap"][key] = float(lap[1])
    if m := re.search(r"hubs (\d+) \(of (\d+) candidates.*components (\d+), largest (\d+)", line):
        r["hubs"], r["comps"], r["largest"] = int(m[1]), int(m[3]), int(m[4])
    if m := re.search(r"windows: (\d+) \(levels mean ([\d.]+) max (\d+)", line):
        r["win"], r["win_mean"], r["win_max"] = int(m[1]), float(m[2]), int(m[3])
    if m := re.search(r"local spectral test: (\d+) columns; windows gathered ([\d.]+) obs per obs", line):
        r["loc_cols"], r["loc_gather"] = int(m[1]), float(m[2])
    if m := re.match(r"\s+(local|hub|rigid|condensed)\s+(\d+) columns,\s+([\d.]+) thread-s,\s+([\d.]+) obs scanned per obs", line):
        r["sz_" + m[1]] = (int(m[2]), float(m[3]), float(m[4]))
    if m := re.search(r"Z, SZ: (\d+) columns.*nnz\(Z\) (\d+), nnz\(SZ\) (\d+)", line):
        r["cand"], r["nnzZ"], r["nnzSZ"] = int(m[1]), int(m[2]), int(m[3])
    if m := re.match(r"FILLSEARCH ([\d.]+)s.*kept (\d+)", line):
        r["search_s"], r["kept"] = float(m[1]), int(m[2])
    if m := re.search(r"FILLBUDGET target (\d+) \(([\d.]+)/obs\)", line):
        r["nobs"] = round(int(m[1]) / float(m[2]))
    if m := re.search(r"symbolic fill (\d+)", line):
        r["sym"] = int(m[1])
    if m := re.search(r"S₀: (\d+) lower nonzeros", line):
        r["s0nnz"] = int(m[1])
    if m := re.match(r"S0FILLOBS ([\d.]+)", line):
        r["fill"] = float(m[1])

ids = sorted({k[0] for k in runs})
sizes = sorted({k[1] for k in runs})


def g(r, k, i=None):
    v = r.get(k)
    if v is None:
        return float("nan")
    return v[i] if i is not None else v


print("work per observation (deterministic); growth = 16M / 1M")
cols = [
    ("hubs", lambda r: g(r, "hubs")),
    ("win", lambda r: g(r, "win")),
    ("winmax", lambda r: g(r, "win_max")),
    ("locgath", lambda r: g(r, "loc_gather")),
    ("szhub", lambda r: g(r, "sz_hub", 2)),
    ("szloc", lambda r: g(r, "sz_local", 2)),
    ("szcond", lambda r: g(r, "sz_condensed", 2)),
    ("cand/kept", lambda r: g(r, "cand") / g(r, "kept")),
    ("SZnnz/obs", lambda r: g(r, "nnzSZ") / g(r, "nobs")),
    ("sym/obs", lambda r: g(r, "sym") / g(r, "nobs")),
    ("fill", lambda r: g(r, "fill")),
]
print(f"{'id':4} {'n':>9} " + " ".join(f"{c:>9}" for c, _ in cols))
for i in ids:
    for n in sizes:
        r = runs.get((i, n))
        if not r or "nobs" not in r:
            continue
        print(f"{i:4} {n:>9} " + " ".join(f"{f(r):9.3f}" for _, f in cols))
    a, b = runs.get((i, sizes[0])), runs.get((i, sizes[-1]))
    if a and b and "nobs" in a and "nobs" in b:
        print(f"{i:4} {'growth':>9} " + " ".join(f"{f(b) / f(a) if f(a) else float('nan'):9.2f}" for _, f in cols))

print("\nlap seconds per million obs (one run); growth = 16M / 1M")
keys = ["spike system, level blocks", "member lists", "hubs", "local spectral test", "global columns", "Z, SZ", "S₀", "LDLᵀ of S₀"]
print(f"{'id':4} {'n':>9} " + " ".join(f"{k[:10]:>10}" for k in keys) + f" {'search':>10}")
for i in ids:
    for n in sizes:
        r = runs.get((i, n))
        if not r or "nobs" not in r:
            continue
        m = r["nobs"] / 1e6
        laps = [next((v for kk, v in r["lap"].items() if kk.startswith(k[:12])), float("nan")) / m for k in keys]
        print(f"{i:4} {n:>9} " + " ".join(f"{x:10.3f}" for x in laps) + f" {g(r, 'search_s') / m:10.3f}")
