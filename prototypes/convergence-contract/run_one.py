"""One solve of an akm_slopes panel: python run_one.py <design> <spec> <n_obs> <precond> <tol> <maxiter>.

Prints one JSON line: iterations, converged, residual, setup/solve seconds.
"""

import json
import sys

sys.path.insert(0, "/Users/kristof/Projects/within")

import os  # noqa: E402

import benchmarks.suites.akm_slopes as akm  # noqa: E402
from benchmarks.suites.akm_slopes import _LADDER, _SPECS, _mover_panel, _slope_case  # noqa: E402

if "EPS" in os.environ:  # the near-shared spec reads the module constant at call time
    akm.NEAR_SHARED_EPS = float(os.environ["EPS"])
from within import LsmrOptions, PreconditionerConfig, solve  # noqa: E402

design, spec, n_obs, precond, tol, maxiter = sys.argv[1:7]
panel = _mover_panel(int(n_obs), _LADDER[design], 42)
case = _slope_case(panel, dict(_SPECS)[spec], 42)
# WLAW=w2 | w12: observation weights 10^U(-1, 1) or 10^U(-6, 6) (hard-cases.toml's spread), seed 7.
wlaw = os.environ.get("WLAW")
weights = None
if wlaw:
    import numpy as np

    half = {"w2": 1.0, "w12": 6.0}[wlaw]
    weights = 10.0 ** np.random.default_rng(7).uniform(-half, half, size=len(case.y))
p = getattr(PreconditionerConfig, precond)
p = p() if callable(p) else p
r = solve(
    case.effects,
    case.y,
    weights=weights,
    options=LsmrOptions(tol=float(tol), maxiter=int(maxiter)),
    preconditioner=p,
)
print(
    json.dumps(
        dict(
            design=design,
            spec=spec,
            eps=float(os.environ.get("EPS", akm.NEAR_SHARED_EPS)),
            wlaw=wlaw,
            n_obs=int(n_obs),
            rows=len(case.y),
            precond=precond,
            tol=float(tol),
            maxiter=int(maxiter),
            iterations=r.iterations,
            converged=r.converged,
            residual=r.residual,
            setup=r.time_setup,
            solve=r.time_solve,
        )
    ),
    flush=True,
)
