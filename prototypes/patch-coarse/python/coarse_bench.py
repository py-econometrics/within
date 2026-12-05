"""One cell: python coarse_bench.py <mobility> <spec> <n_obs> <config>. Prints one JSON line."""

import json
import resource
import sys
import time

sys.path.insert(0, "/Users/kristof/Projects/within")

from benchmarks._problems import AssortativeMobility  # noqa: E402
from benchmarks.suites.akm_slopes import _SPECS, _mover_panel, _slope_case  # noqa: E402
from within import LsmrOptions, PreconditionerConfig, solve  # noqa: E402

mobility, spec, n_obs, config = (
    float(sys.argv[1]),
    sys.argv[2],
    int(sys.argv[3]),
    sys.argv[4],
)
seed = 42
t0 = time.perf_counter()
panel = _mover_panel(n_obs, AssortativeMobility(mobility=mobility), seed)
case = _slope_case(panel, dict(_SPECS)[spec], seed)
gen = time.perf_counter() - t0
precond = {
    "coarse": PreconditionerConfig.Coarse(),
    "schwarz": PreconditionerConfig.Additive(),
}[config]
r = solve(
    case.effects,
    case.y,
    options=LsmrOptions(tol=1e-8, maxiter=20_000),
    preconditioner=precond,
)
print(
    json.dumps(
        dict(
            mobility=mobility,
            spec=spec,
            n_obs=len(case.y),
            n_levels=panel.n_levels,
            config=config,
            iterations=r.iterations,
            converged=r.converged,
            setup_s=round(r.time_setup, 3),
            solve_s=round(r.time_solve, 3),
            gen_s=round(gen, 1),
            peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
        )
    ),
    flush=True,
)
