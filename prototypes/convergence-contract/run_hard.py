"""Solve every response column of the hard-cases.toml panels singly, under each preconditioner.

python run_hard.py <panel dir from hard_cases.py> <precond,...> [tol] [maxiter]

hard_cases.py (origin/prototype/660-batch-rhs, probe-649/) writes one directory per case:
codes{i}.u32, wslope{k}.f64, fslope{k}.f64, optional weights.f64, ys.f64 (columns stacked).
The "-perm" twins hold the same columns reversed and are skipped: a single solve does not see
column order. Prints one JSON line per (case, column, preconditioner).
"""

import json
import os
import sys

import numpy as np

from within import Effect, LsmrOptions, PreconditionerConfig, solve

root, preconds = sys.argv[1], sys.argv[2].split(",")
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-8
maxiter = int(sys.argv[4]) if len(sys.argv) > 4 else 30000

for case in sorted(os.listdir(root)):
    d = os.path.join(root, case)
    if case.endswith("-perm") or not os.path.isdir(d):
        continue
    rd = lambda n, dt: np.fromfile(os.path.join(d, n), dtype=dt)  # noqa: E731
    codes = [rd(f"codes{i}.u32", np.uint32) for i in range(3)]
    n = len(codes[0])
    ws = [rd(f, np.float64) for f in sorted(os.listdir(d)) if f.startswith("wslope")]
    fs = [rd(f, np.float64) for f in sorted(os.listdir(d)) if f.startswith("fslope")]
    weights = (
        rd("weights.f64", np.float64)
        if os.path.exists(os.path.join(d, "weights.f64"))
        else None
    )
    ys = rd("ys.f64", np.float64).reshape(-1, n)
    effects = [
        Effect(codes[0], True, ws or None),
        Effect(codes[1], True, fs or None),
        Effect(codes[2], True, None),
    ]
    for j, y in enumerate(ys):
        for name in preconds:
            p = getattr(PreconditionerConfig, name)
            p = p() if callable(p) else p
            rec = dict(
                case=case, column=j, rows=n, precond=name, tol=tol, maxiter=maxiter
            )
            try:
                r = solve(
                    effects,
                    y,
                    weights=weights,
                    options=LsmrOptions(tol=tol, maxiter=maxiter),
                    preconditioner=p,
                )
                rec.update(
                    iterations=r.iterations,
                    converged=r.converged,
                    residual=r.residual,
                    setup=r.time_setup,
                    solve=r.time_solve,
                )
            except Exception as e:  # a refusal is a result too
                rec.update(error=f"{type(e).__name__}: {e}")
            print(json.dumps(rec), flush=True)
