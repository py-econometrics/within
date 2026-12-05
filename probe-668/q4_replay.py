"""#668 Q4: replay climb rules on recorded Schwarz histories, check against the real handoffs.

Model per run: total solve = t_S(k*) + coarse build + coarse solve from the start (an upper bound:
the handoff resumes from the iterate). Without a firing, total = Schwarz alone. Regret = total /
min(Schwarz alone, coarse build + coarse solve). Usage: q4_replay.py q4.log q4h/ q4c.log
(q4c.log: coarse from the start timed alone; q4.log's coarse solve time included the handoffs).
"""

import math
import re
import sys
from collections import defaultdict

log, hdir = sys.argv[1], sys.argv[2]
TOL = 1e-8


def stale(w, t):
    def fire(rs):
        run = 0
        for k in range(1, len(rs)):
            run = run + 1 if rs[k - 1] > 0 and rs[k] / rs[k - 1] > t else 0
            if run >= w:
                return k
        return None

    return fire


def rem(w, limit):
    def fire(rs):
        ls = [math.log10(max(r, 1e-300)) for r in rs]
        for k in range(w, len(ls)):
            rate = (ls[k - w] - ls[k]) / w
            left = ls[k] - math.log10(TOL)
            if left > 0 and (rate <= 0 or left / rate > limit):
                return k
        return None

    return fire


RULES = {
    "stale:4:0.7": stale(4, 0.7),
    "stale:8:0.8": stale(8, 0.8),
    "stale:16:0.9": stale(16, 0.9),
    "stale:32:0.95": stale(32, 0.95),
    "rem:10:50": rem(10, 50),
    "rem:10:100": rem(10, 100),
    "rem:20:100": rem(20, 100),
    "rem:20:200": rem(20, 200),
}

runs = {}
cur = None
for line in open(log):
    if line.startswith("#####"):
        cur = {"tag": line.split()[1], "handoff": {}}
        runs[cur["tag"]] = cur
    elif line.startswith("RESULT schwarz alone"):
        m = re.search(r"within-lsmr (\d+) its, stop (\w+)", line)
        cur["s_its"], cur["s_stop"] = int(m.group(1)), m.group(2)
    elif line.startswith("RESULT") and "patch coarse" in line:
        cur["c_its"] = int(re.search(r"within-lsmr (\d+) its", line).group(1))
        cur["c_solve"] = float(re.search(r"\(solve ([\d.]+)s\)", line).group(1))
        cur["build"] = float(re.search(r"\)\s+build ([\d.]+)s", line).group(1))
    elif line.startswith("HANDOFF"):
        rule = line.split()[1].rstrip(":")
        m = re.search(r"model total solve ([\d.]+)s", line)
        its = re.search(r"within-lsmr (\d+) its, stop (\w+)", line)
        k = re.search(r"climbed at (\d+)", line)
        cur["handoff"][rule] = {
            "total": float(m.group(1)),
            "its": int(its.group(1)),
            "stop": its.group(2),
            "k": int(k.group(1)) if k else None,
        }


if len(sys.argv) > 3:
    tag = None
    for line in open(sys.argv[3]):
        if line.startswith("#####"):
            tag = line.split()[1]
        elif line.startswith("RESULT") and tag in runs:
            runs[tag]["c_its"] = int(re.search(r"within-lsmr (\d+) its", line).group(1))
            runs[tag]["c_solve"] = float(re.search(r"\(solve ([\d.]+)s\)", line).group(1))
            runs[tag]["build"] = float(re.search(r"\)\s+build ([\d.]+)s", line).group(1))


def hist(tag, kind):
    try:
        rows = [l.split() for l in open(f"{hdir}/{tag}.{kind}")]
    except FileNotFoundError:
        return [], []
    return [float(r[1]) for r in rows], [float(r[2]) for r in rows]


print("## Model (replay) against real handoffs\n")
print("| run | Schwarz its | coarse its | best fixed | " + " | ".join(RULES) + " |")
print("|---|---|---|---|" + "---|" * len(RULES))
worst = defaultdict(float)
gaps = []
for tag, r in runs.items():
    if tag.startswith("hard_") or "build" not in r:
        continue
    rs, ts = hist(tag, "schwarz")
    if not rs:
        continue
    t_s = ts[-1]
    t_c = r["build"] + r["c_solve"]
    best = min(t_s, t_c)
    cells = []
    for name, fire in RULES.items():
        k = fire(rs)
        model = t_s if k is None else ts[k] + t_c
        reg = model / best
        worst[name] = max(worst[name], reg)
        real = r["handoff"].get(name)
        txt = f"{'–' if k is None else k + 1}: {reg:.2f}"
        if real:
            rreg = real["total"] / best
            txt += f" ({rreg:.2f})"
            gaps.append((real["k"] or 0) - (0 if k is None else k + 1))
        cells.append(txt)
    print(f"| {tag} | {r['s_its']} | {r['c_its']} | {best:.2f}s | " + " | ".join(cells) + " |")
print("\nCell: firing iteration (– none): modelled regret (real handoff's regret).")
print("\nWorst modelled regret per rule: " + ", ".join(f"{k} {v:.2f}" for k, v in worst.items()))
print(f"Replayed vs real firing iteration, max |gap|: {max(map(abs, gaps)) if gaps else '-'}")

print("\n## Hard cases\n")
bad = []
n = 0
for tag, r in runs.items():
    if not tag.startswith("hard_"):
        continue
    n += 1
    for rule, h in r["handoff"].items():
        if h["stop"] not in ("NormalEquationTolerance", "ResidualTolerance", "ZeroRhs") or h[
            "its"
        ] > max(r.get("s_its", 10**9), r.get("c_its", 0)):
            bad.append((tag, rule, h["its"], h["stop"], r.get("s_its"), r.get("c_its")))
climbs = defaultdict(int)
for tag, r in runs.items():
    if tag.startswith("hard_"):
        for rule, h in r["handoff"].items():
            climbs[rule] += h["k"] is not None
print(f"{n} hard cases. Climbs per rule: " + ", ".join(f"{k} {v}" for k, v in climbs.items()))
print(f"Uncertified, or more iterations than both Schwarz alone and coarse from the start: {len(bad)}")
for b in bad:
    print("  ", b)

print("\n| hard case | Schwarz its | coarse its | " + " | ".join(RULES) + " |")
print("|---|---|---|" + "---|" * len(RULES))
for tag, r in runs.items():
    if tag.startswith("hard_") and r["handoff"]:
        cells = [f"{h['its']}{'*' if h['k'] else ''}" for h in (r["handoff"][k] for k in RULES)]
        print(f"| {tag[5:]} | {r.get('s_its')} | {r.get('c_its')} | " + " | ".join(cells) + " |")
print("(* climbed)")
