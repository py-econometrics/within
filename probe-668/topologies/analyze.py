"""#668 topology set: which panels climb to the coarse rung, and which factors drive what.

    python analyze.py <topologies dir>

Climb: main's Staleness(4, 0.7) replayed on each panel's recorded Schwarz history (hist/<id>.schwarz,
the relative residual the ladder's escalation policy sees), as probe-668/q4_replay.py does. Main
effects per factor (resolution IV: clear of two-factor interactions), within each fraction and pooled:
mean over the high level minus mean over the low level, of log10 Schwarz iterations, of the climb
indicator, and of log10 fill (all hubs over 8× mean reach, no budget).
"""

import math
import os
import sys

D = sys.argv[1]
FACTORS = "ABCDEFGHJKL"
NAMES = {
    "A": "mobility 0.05 (vs 0.001)", "B": "sorting 1e4 (vs 1)", "C": "heavy size tail (vs thin)",
    "D": "50 communities, 99% own (vs 5, 80%)", "E": "20 years (vs 5)", "F": "20 workers/firm (vs 2)",
    "G": "unbalanced (vs balanced)", "H": "firm slopes only (vs both)", "J": "weights (vs none)",
    "K": "spec pseudo-factor K", "L": "spec pseudo-factor L",
}


def stale(rs, w=4, t=0.7):
    run = 0
    for k in range(1, len(rs)):
        run = run + 1 if rs[k - 1] > 0 and rs[k] / rs[k - 1] > t else 0
        if run >= w:
            return k + 1  # 1-based iteration of the firing
    return None


signs = {}
for line in open(os.path.join(D, "design.txt")):
    f = line.split()
    if f and f[0][0] in "th" and f[0][1:].isdigit():
        signs[f[0]] = {c: (1 if s == "+" else -1) for c, s in zip(FACTORS, f[1])}

rows = {}
lines = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "describe.tsv"))]
head = lines[0]
for f in lines[1:]:
    if len(f) < len(head):
        continue
    r = dict(zip(head, f))
    its = r["schwarz_its"]
    capped = its.startswith(">=")
    r["its_n"] = int(its.lstrip(">="))
    r["capped"] = capped
    r["fill_n"] = float(r["fill"]) if r["fill"] else float("nan")
    h = os.path.join(D, "hist", r["id"] + ".schwarz")
    rs = [float(x.split()[1]) for x in open(h)] if os.path.exists(h) else []
    r["fire"] = stale(rs)
    rows[r["id"]] = r

print(f"{'id':5} {'its':>7} {'climb at':>8} {'fill':>7}  live  largest  windows  islands")
for pid, r in rows.items():
    fire = r["fire"] if r["fire"] else "-"
    print(f"{pid:5} {r['schwarz_its']:>7} {fire!s:>8} {r['fill_n']:7.3f}  {r['live']:>6} {r['largest_levels']:>7} {r['windows']:>7} {r['island_cols']:>7}")

climb = [p for p, r in rows.items() if r["fire"]]
print(f"\nclimbs: {len(climb)} of {len(rows)} (tuning {sum(p[0]=='t' for p in climb)}, holdout {sum(p[0]=='h' for p in climb)})")
print("climbing panels with fill > 0.30 (all hubs, no budget):",
      ", ".join(f"{p} ({rows[p]['fill_n']:.2f})" for p in climb if rows[p]["fill_n"] > 0.30) or "none")


def effect(ids, val):
    hi = [val(rows[p]) for p in ids if signs[p][c] > 0]
    lo = [val(rows[p]) for p in ids if signs[p][c] < 0]
    hi = [x for x in hi if not math.isnan(x)]
    lo = [x for x in lo if not math.isnan(x)]
    return sum(hi) / len(hi) - sum(lo) / len(lo) if hi and lo else float("nan")


measures = {
    "log10 its": lambda r: math.log10(r["its_n"]),
    "climb": lambda r: 1.0 if r["fire"] else 0.0,
    "log10 fill": lambda r: math.log10(max(r["fill_n"], 1e-6)),
}
print("\nmain effects (high − low): tuning / holdout / pooled")
print(f"{'factor':40}" + "".join(f"{m:>26}" for m in measures))
for c in FACTORS:
    out = f"{c} {NAMES[c]:38}"
    for m, val in measures.items():
        e = [effect([p for p in rows if p[0] == fr], val) for fr in "th"] + [effect(list(rows), val)]
        out += f"{e[0]:>8.2f}/{e[1]:>6.2f}/{e[2]:>7.2f}   "
    print(out)

SPEC = {(-1, -1): "near-shared 1e-3", (1, -1): "near-shared 1e-7", (-1, 1): "experience/tenure", (1, 1): "independent t3"}
print("\nslope spec (4 levels, from K and L): mean over its panels, pooled")
for key, name in SPEC.items():
    ids = [p for p in rows if (signs[p]["K"], signs[p]["L"]) == key]
    if not ids:
        continue
    line = f"  {name:20} n={len(ids):2}"
    for m, val in measures.items():
        xs = [val(rows[p]) for p in ids]
        xs = [x for x in xs if not math.isnan(x)]
        line += f"   {m} {sum(xs) / len(xs):6.2f}"
    print(line)
