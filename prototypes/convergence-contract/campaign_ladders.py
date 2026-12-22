"""C2/C3 verdicts on the campaign's own ladders (n and ε), from results*.jsonl."""

import glob
import json
import math

TAU = 0.04


def P(n):
    return math.log(n) ** 1.5


runs = {}
for f in sorted(glob.glob(__file__.rsplit("/", 1)[0] + "/results*.jsonl")):
    last = None
    for line in open(f):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if "peak_rss" in r:
            if last is not None:
                last["peak"] = r["peak_rss"]
            continue
        r.setdefault("eps", 1e-3)
        runs[(r["design"], r["spec"], r["eps"], r["n_obs"], r["precond"])] = r
        last = r


def ladder(design, spec, eps, sizes, pre, cls="H"):
    ks = [runs.get((design, spec, eps, n, pre)) for n in sizes]
    pairs = [(n, r) for n, r in zip(sizes, ks) if r]
    if len(pairs) < 2:
        return
    n1, r1 = pairs[0]
    print(f"\n{pre} on {design} {spec} eps={eps} [{cls}]")
    for n, r in pairs:
        J = runs.get((design, spec, eps, n, "Diagonal"))
        kj = J["iterations"] if J else None
        poly = r1["iterations"] * P(n) / P(n1)
        env = poly if cls == "E" else max(poly, kj or 0)
        ok = r["converged"] and r["iterations"] <= env * (1 + TAU)
        pk = r.get("peak", 0) / n
        pk1 = r1.get("peak", 1) / n1
        ok3 = pk / pk1 <= P(n) / P(n1) * (1 + TAU)
        print(
            f"  n={n:>9,} k={r['iterations']:>5} poly={poly:>7.0f} J={kj} {'ok' if ok else 'BREAK'}"
            f" | peak/obs ratio {pk / pk1:.2f} vs {P(n) / P(n1) * (1 + TAU):.2f} {'ok' if ok3 else 'BREAK'}"
            f" | setup {r['setup']:.2f}s"
        )


def eps_ladder(design, n, epss, pre):
    print(f"\nε-ladder {pre} on {design} n={n}")
    k1 = runs[(design, "near_shared_year", epss[0], n, pre)]["iterations"]
    for e in epss:
        r = runs.get((design, "near_shared_year", e, n, pre))
        J = runs.get((design, "near_shared_year", e, n, "Diagonal"))
        if not r:
            continue
        env = max(k1, J["iterations"])
        print(
            f"  eps={e:<7g} k={r['iterations']:>5} J={J['iterations']:>5} env={env * (1 + TAU):>7.0f} {'ok' if r['iterations'] <= env * (1 + TAU) else 'BREAK'}"
        )


S = [250_000, 1_000_000, 4_000_000]
for d in ["mobility=0.001", "mobility=0.05", "sorting=1e4"]:
    for pre in ["Additive", "Coarse", "Adaptive", "Diagonal"]:
        ladder(
            d,
            "near_shared_year",
            1e-3,
            ([50_000] if d == "mobility=0.05" else []) + S,
            pre,
        )
for d in ["mobility=0.001", "mobility=0.05"]:
    for pre in ["Additive", "Coarse", "Diagonal"]:
        ladder(d, "experience_tenure", 1e-3, S, pre)
for d in ["mobility=0.05", "sorting=1e4"]:
    ladder(d, "intercepts", 1e-3, S, "Additive", "E")
for pre in ["Additive", "Coarse"]:
    eps_ladder("mobility=0.05", 250_000, [0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6], pre)
