# ruff: noqa
"""#614's untested cells, drawn as make_scaled.py draws its panels (same _mover_panel, seed 0).
usage: make_cells.py PORT OUT design:spec:n:variant ...
variant: full (worker, firm, year), weighted (full plus lognormal w), two (worker and firm only),
worker_only / firm_only (the other term's slopes dropped), multi (worker [year, experience], firm [spec's, tenure])."""

import sys
from pathlib import Path
import numpy as np

port, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(port))
from benchmarks.suites.akm_slopes import _LADDER, _SPECS, _mover_panel
from benchmarks._problems import _make_response

specs = dict(_SPECS)
for job in sys.argv[3:]:
    design, spec, n, variant = job.split(":")
    n = int(float(n))
    name = f"akm_{design.replace('=', '')}_{spec}_{n // 1000}k_{variant}"
    if (out / f"{name}.npz").exists():
        continue
    panel = _mover_panel(n, _LADDER[design], 0)
    rng = np.random.default_rng(0)
    y = _make_response(panel.codes, panel.n_levels, rng)
    worker, firm = specs[spec](panel, rng)
    if variant == "worker_only":
        firm = None
    elif variant == "firm_only":
        worker = None
    elif variant == "multi":
        worker = [*(worker or []), panel.experience]
        firm = [*(firm or []), panel.tenure]
    for factor, slopes in ((0, worker), (1, firm)):
        for z in slopes or ():
            y += (
                z
                * (0.5 * rng.standard_normal(panel.n_levels[factor]))[
                    panel.codes[factor]
                ]
            )
    codes = panel.codes if variant != "two" else panel.codes[:2]
    arrays = {"y": y}
    if variant == "weighted":
        arrays["w"] = np.random.default_rng(7).lognormal(0.0, 1.0, len(y))
    for i, (c, sl) in enumerate(zip(codes, [worker, firm, None])):
        arrays[f"codes_{i}"] = c
        for j, z in enumerate(sl or []):
            arrays[f"slopes_{i}_{j}"] = np.asarray(z, dtype=np.float64)
    np.savez(out / f"{name}.npz", **arrays)
    print(name, len(y), [len(np.unique(c)) for c in codes], flush=True)
