"""Apply the convergence contract to every collected ladder; print the verdict table.

Contract terms (see docs/convergence_contract.md):
  growth  E:   k(n) <= k(n1) * P(n)/P(n1) * (1+tau)
          H/O: k(n) <= max(k(n1) * P(n)/P(n1), kJ(n)) * (1+tau)
  resource per observation r(n)/n <= r(n1)/n1 * P(n)/P(n1) * (1+tau)
  P(n) = (ln n)^1.5, tau = 0.04.
"""

import json
import math
import sys

TAU = 0.04
P = lambda n: math.log(n) ** 1.5  # noqa: E731

# Jacobi (fixed Diagonal) reference, current main, 4 threads, tol 1e-8: filled from results.jsonl.
JAC: dict[tuple[str, int], int] = {}
for line in open(sys.argv[1]):
    r = json.loads(line) if line.startswith("{") else None
    if r and r.get("precond") == "Diagonal" and r["converged"]:
        JAC[(f"{r['design']} {r['spec']}", r["n_obs"])] = r["iterations"]

K = 1_000
M = 1_000_000
NS = {
    "sorted": "sorting=1e4 near_shared_year",
    "m001": "mobility=0.001 near_shared_year",
    "m05": "mobility=0.05 near_shared_year",
    "m05i": "mobility=0.05 intercepts",
    "sorti": "sorting=1e4 intercepts",
}


def growth(cls, panel, sizes, ks):
    """Per-size verdicts against the iteration envelope; None where k is censored (>B)."""
    out = []
    n1, k1 = sizes[0], ks[0]
    for n, k in zip(sizes, ks):
        poly = k1 * P(n) / P(n1)
        jac = JAC.get((NS.get(panel, panel), n))
        env = poly if cls == "E" else max(poly, jac or 0)
        ok = k <= env * (1 + TAU)
        out.append((n, k, round(poly), jac, "ok" if ok else "BREAK"))
    return out


def resource(sizes, values):
    """Per-observation growth of one resource against P."""
    n1, v1 = sizes[0], values[0] / sizes[0]
    out = []
    for n, v in zip(sizes, values):
        ratio = (v / n) / v1
        allowed = P(n) / P(n1) * (1 + TAU)
        out.append(
            (
                n,
                round(ratio, 2),
                round(allowed, 2),
                "ok" if ratio <= allowed else "BREAK",
            )
        )
    return out


LADDERS = [
    # (variant, class, panel, sizes, iterations)
    (
        "one-level Schwarz, fixed (#611)",
        "H",
        "sorted",
        [250 * K, M, 4 * M, 10 * M],
        [271, 465, 381, 387],
    ),
    (
        "climb, rigid declined (#611 base)",
        "H",
        "sorted",
        [250 * K, M, 4 * M, 10 * M],
        [298, 463, 665, 444],
    ),
    (
        "component gauges (#612 Q1)",
        "H",
        "sorted",
        [250 * K, M, 4 * M, 10 * M],
        [276, 362, 399, 302],
    ),
    ("aggregates θ=0.01 (#612 Q2)", "H", "sorted", [250 * K, M, 4 * M], [87, 97, 97]),
    (
        "raw + pairs, mean origin (#614 Q1)",
        "H",
        "sorted",
        [250 * K, M, 4 * M, 10 * M],
        [190, 233, 227, 232],
    ),
    (
        "raw + pairs, memory round (#614)",
        "H",
        "sorted",
        [250 * K, M, 4 * M, 10 * M],
        [177, 233, 226, 230],
    ),
    (
        "raw + pairs + aggregates (#614 Q3)",
        "H",
        "sorted",
        [250 * K, M, 4 * M],
        [70, 84, 86],
    ),
    (
        "caller-coordinate pairs + rung (#614 final)",
        "H",
        "sorted",
        [250 * K, M, 4 * M, 10 * M, 20 * M],
        [118, 127, 101, 71, 71],
    ),
    (
        "one-level Schwarz, fixed (#612 tension)",
        "H",
        "m001",
        [250 * K, M, 4 * M],
        [1951, 4364, 4639],
    ),
    (
        "climb to rigid (#611 base)",
        "H",
        "m001",
        [250 * K, M, 4 * M, 10 * M],
        [35, 53, 48, 50],
    ),
    (
        "one gauge per component (tension)",
        "H",
        "m001",
        [250 * K, M, 4 * M],
        [970, 1335, 1553],
    ),
    (
        "rigid + year columns (#612 Q4)",
        "H",
        "m001",
        [250 * K, M, 4 * M, 10 * M],
        [30, 42, 42, 44],
    ),
    (
        "climb to rigid (#614 table, base+rung)",
        "H",
        "m05",
        [250 * K, M, 4 * M],
        [52, 59, 63],
    ),
    (
        "deflation + level blocks (a82fbfd5)",
        "H",
        "m05",
        [50 * K, 250 * K, M],
        [238, 361, 730],
    ),
    (
        "patch spike (proto/patch-coarse-space)",
        "H",
        "m05",
        [M, 3 * M, 10 * M, 30 * M],
        [50, 51, 65, 50],
    ),
    (
        "patch spike, experience+tenure",
        "H",
        "m05et",
        [M, 3 * M, 10 * M, 30 * M],
        [42, 50, 47, 52],
    ),
]

RESOURCES = [
    # (variant, quantity, sizes, values)
    (
        "aggregates θ=0.01 (#612 Q2)",
        "end peak MB",
        [250 * K, M, 4 * M],
        [172 * 1.16, 727 * 1.27, 3029 * 1.96],
    ),
    (
        "component gauges (#612 Q1)",
        "end peak MB",
        [250 * K, M, 4 * M, 10 * M],
        [172 * 1.05, 727 * 1.19, 3029 * 1.33, 7503 * 1.43],
    ),
    (
        "raw + pairs + aggregates (#614 Q3)",
        "end peak MB",
        [250 * K, M, 4 * M],
        [205, 922, 5986],
    ),
    (
        "raw + pairs, mean origin (#614 Q1)",
        "end peak MB",
        [250 * K, M, 4 * M, 10 * M],
        [163, 655, 2581, 6534],
    ),
    (
        "raw + pairs, memory round (#614)",
        "end peak MB",
        [250 * K, M, 4 * M, 10 * M],
        [159, 623, 2481, 6258],
    ),
    (
        "one-level Schwarz base (#614 baseline)",
        "end peak MB",
        [250 * K, M, 4 * M, 10 * M],
        [172, 727, 3029, 7503],
    ),
    ("rigid (tension)", "coarse columns", [250 * K, M, 4 * M], [6332, 25772, 90796]),
    (
        "one gauge per component (tension)",
        "coarse columns",
        [250 * K, M, 4 * M],
        [5866, 24011, 84660],
    ),
    (
        "deflation + level blocks (a82fbfd5)",
        "live columns",
        [50 * K, 250 * K, M],
        [96, 486, 1639],
    ),
    (
        "deflation + level blocks (a82fbfd5)",
        "stored MB",
        [50 * K, 250 * K, M],
        [0.3, 2.5, 13.2],
    ),
    (
        "patch spike",
        "coarse columns",
        [M, 3 * M, 10 * M, 30 * M],
        [18316, 38392, 130590, 317263],
    ),
    (
        "patch spike",
        "factor values",
        [M, 3 * M, 10 * M, 30 * M],
        [255347, 623050, 3023138, 9513208],
    ),
    ("patch spike", "peak GB", [M, 3 * M, 10 * M, 30 * M], [0.28, 0.77, 2.46, 7.30]),
    ("patch spike", "build s", [M, 3 * M, 10 * M, 30 * M], [0.38, 0.93, 3.98, 15.74]),
    (
        "patch spike, older config",
        "factor values",
        [3 * M, 10 * M, 30 * M, 100 * M],
        [155001, 559256, 1055760, 19674036],
    ),
    (
        "patch spike, older config",
        "peak GB",
        [3 * M, 10 * M, 30 * M, 100 * M],
        [0.72, 2.34, 6.59, 23.59],
    ),
]

if __name__ == "__main__":
    print("Jacobi reference:", {f"{k[0]} @ {k[1]}": v for k, v in sorted(JAC.items())})
    for name, cls, panel, sizes, ks in LADDERS:
        print(f"\n{name} [{cls}, {panel}]")
        for row in growth(cls, panel, sizes, ks):
            print("   n={:>10,} k={:>5} polylog={:>5} jacobi={} {}".format(*row))
    for name, q, sizes, vals in RESOURCES:
        print(f"\n{name}: {q} per obs, ratio vs first / allowed")
        for row in resource(sizes, vals):
            print("   n={:>11,} {:>5} / {:>5} {}".format(*row))
