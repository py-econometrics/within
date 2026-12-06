"""#668 climb rule on the topology set: replay rules on the recorded Schwarz histories, no new solves.

    python climb.py <topologies dir> [c ...]

Per panel: N Schwarz-alone iterations (hist/<id>.schwarz, cap 5000), seconds per iteration t and
Schwarz build B from schwarz_cost.tsv (one run, 20 iterations, same process). The coarse build is
not known for the construction still to be designed, so it is modelled as C = c·B (c = 1, 2, 4).

Construction-free verdicts, with the coarse solve taken as free after climbing (the best case for
climbing):
  wasted climb  fired at k while the Schwarz time left, (N−k)·t, was below C: climbing cost more
                than finishing on Schwarz even if the coarse rung solved instantly. Regret bound
                (k·t + C) / (N·t).
  hard panel    N ≥ 1000: the coarse rung is wanted; report the firing iteration, and the Schwarz
                time spent before it as a multiple of C (lateness).
Rules: Staleness(w, θ) as main's ladder; ski rental (climb once the Schwarz solve time spent
reaches C); ski rental gated by Staleness(4, 0.7); a cost-aware projected remainder.
"""

import math
import os
import sys

D = sys.argv[1]
CS = [float(x) for x in sys.argv[2:]] or [1.0, 2.0, 4.0]
TOL = 1e-8
HARD = 1000

cost = {}
for i, line in enumerate(open(os.path.join(D, "schwarz_cost.tsv"))):
    f = line.split()
    if i == 0 or len(f) < 4:
        continue
    cost[f[0]] = (float(f[1]), float(f[2]) / int(f[3]))

panels = {}
for pid, (b, t) in cost.items():
    rs = [float(x.split()[1]) for x in open(os.path.join(D, "hist", pid + ".schwarz"))]
    panels[pid] = (rs, b, t)


def stale(w, th):
    def fire(rs, t, C):
        run = 0
        for k in range(1, len(rs)):
            run = run + 1 if rs[k - 1] > 0 and rs[k] / rs[k - 1] > th else 0
            if run >= w:
                return k + 1
        return None
    return fire


def ski(rs, t, C):
    k = math.ceil(C / t)
    return k if k < len(rs) else None


def ski_gated(rs, t, C):
    s = stale(4, 0.7)(rs, t, C)
    if s is None:
        return None
    k = max(s, math.ceil(C / t))
    return k if k < len(rs) else None


def remainder(w=10):
    def fire(rs, t, C):
        for k in range(w, len(rs)):
            a, b = rs[k - w], rs[k]
            if a <= 0 or b <= 0:
                continue
            rate = (math.log10(a) - math.log10(b)) / w
            left = math.log10(b) - math.log10(TOL)
            if left > 0 and (rate <= 0 or left / rate * t > C):
                return k + 1
        return None
    return fire


RULES = {
    "stale 4, 0.7 (main)": stale(4, 0.7),
    "stale 8, 0.8": stale(8, 0.8),
    "stale 16, 0.9": stale(16, 0.9),
    "ski rental": ski,
    "ski rental + stale 4, 0.7": ski_gated,
    "remainder w10, cost-aware": remainder(10),
}

hard = sorted(p for p, (rs, _, _) in panels.items() if len(rs) >= HARD)
print(f"panels {len(panels)}, hard (N ≥ {HARD}): {', '.join(hard)}")
for c in CS:
    print(f"\n=== coarse build C = {c:g} × Schwarz build")
    print(f"{'rule':28} {'fires':>5} {'wasted':>6} {'worst regret ≥':>14}  hard panels: firing it (spent/C)")
    for name, rule in RULES.items():
        fired = wasted = 0
        worst, worst_id = 1.0, ""
        for pid, (rs, b, t) in panels.items():
            N, C = len(rs), c * b
            k = rule(rs, t, C)
            if k is None:
                continue
            fired += 1
            if (N - k) * t < C:
                wasted += 1
                r = (k * t + C) / (N * t)
                if r > worst:
                    worst, worst_id = r, pid
        hs = []
        for pid in hard:
            rs, b, t = panels[pid]
            k = rule(rs, t, c * b)
            hs.append(f"{pid} {k}({k * t / (c * b):.1f})" if k else f"{pid} MISS")
        print(f"{name:28} {fired:5} {wasted:6} {worst:9.2f} {worst_id:4}  " + ", ".join(hs))
