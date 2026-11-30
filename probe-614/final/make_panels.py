# ruff: noqa
"""#614 follow-up panels, drawn as make_cells.py draws (same _mover_panel, seed 0).
usage: make_panels.py PORT OUT design:spec:n ...
spec: near_two (worker [year, tenure], firm [year+eps, tenure+eps]: two near-shared covariates),
near_multi (make_cells' multi on near_shared_year), experience_tenure, shared_year (exact)."""

import sys
from pathlib import Path
import numpy as np

port, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(port))
from benchmarks.suites.akm_slopes import _LADDER, _SPECS, _mover_panel, NEAR_SHARED_EPS
from benchmarks._problems import _make_response

specs = dict(_SPECS)
for job in sys.argv[3:]:
    design, spec, n = job.split(":")
    n = int(float(n))
    name = f"akm_{design.replace('=', '')}_{spec}_{n // 1000}k"
    if (out / f"{name}.npz").exists():
        continue
    panel = _mover_panel(n, _LADDER[design], 0)
    rng = np.random.default_rng(0)
    y = _make_response(panel.codes, panel.n_levels, rng)
    if spec == "near_two":
        e = lambda: NEAR_SHARED_EPS * rng.standard_normal(len(panel.year))
        worker = [panel.year, panel.tenure]
        firm = [panel.year + e(), panel.tenure + e()]
    elif spec == "near_multi":
        worker, firm = specs["near_shared_year"](panel, rng)
        worker, firm = [*worker, panel.experience], [*firm, panel.tenure]
    else:
        worker, firm = specs[spec](panel, rng)
    for factor, slopes in ((0, worker), (1, firm)):
        for z in slopes or ():
            y += (
                z
                * (0.5 * rng.standard_normal(panel.n_levels[factor]))[
                    panel.codes[factor]
                ]
            )
    arrays = {"y": y}
    for i, (c, sl) in enumerate(zip(panel.codes, [worker, firm, None])):
        arrays[f"codes_{i}"] = c
        for j, z in enumerate(sl or []):
            arrays[f"slopes_{i}_{j}"] = np.asarray(z, dtype=np.float64)
    np.savez(out / f"{name}.npz", **arrays)
    print(name, len(y), panel.n_levels, flush=True)
