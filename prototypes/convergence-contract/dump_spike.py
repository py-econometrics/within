"""Write an akm_slopes case in the patch spike's generic panel format.

python dump_spike.py <design> <spec> <n_obs> <outdir>     (EPS=… overrides the near-shared ε,
WLAW=w2|w12 adds run_one.py's observation weights)

The case is run_one.py's (seed 42, same response), so the spike and the campaign solve the same
system. Format (prototypes/patch-coarse/python/dump_gen.py on proto/patch-coarse-space):
meta.txt ("K", then per term "intercept has_slope"), t{k}.u32, t{k}.slope.f64, resp.f64.
"""

import os
import sys

import numpy as np

sys.path.insert(0, "/Users/kristof/Projects/within")

import benchmarks.suites.akm_slopes as akm  # noqa: E402
from benchmarks._problems import _make_response  # noqa: E402
from benchmarks.suites.akm_slopes import _LADDER, _SPECS, _mover_panel, _slope_case  # noqa: E402

if "EPS" in os.environ:
    akm.NEAR_SHARED_EPS = float(os.environ["EPS"])

design, spec, n_obs, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
panel = _mover_panel(n_obs, _LADDER[design], 42)
case = _slope_case(panel, dict(_SPECS)[spec], 42)
# Effect is opaque from Python: redraw the slope columns as _slope_case does (same seed, same order).
rng = np.random.default_rng(42)
_make_response(panel.codes, panel.n_levels, rng)
worker_slopes, firm_slopes = dict(_SPECS)[spec](panel, rng)
terms = [
    (panel.codes[0], worker_slopes),
    (panel.codes[1], firm_slopes),
    (panel.codes[2], None),
]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "meta.txt"), "w") as fh:
    fh.write(f"{len(terms)}\n")
    for k, (codes, slopes) in enumerate(terms):
        _, dense = np.unique(codes, return_inverse=True)
        dense.astype("<u4").tofile(os.path.join(out, f"t{k}.u32"))
        slopes = list(slopes or ())
        assert len(slopes) <= 1, "the generic spike takes at most one slope per term"
        if slopes:
            np.asarray(slopes[0], dtype="<f8").tofile(
                os.path.join(out, f"t{k}.slope.f64")
            )
        fh.write(f"1 {int(bool(slopes))}\n")
np.asarray(case.y, dtype="<f8").tofile(os.path.join(out, "resp.f64"))
# WLAW=w2 | w12: run_one.py's weights (10^U(-1, 1) or 10^U(-6, 6), seed 7, caller order).
if os.environ.get("WLAW"):
    half = {"w2": 1.0, "w12": 6.0}[os.environ["WLAW"]]
    w = 10.0 ** np.random.default_rng(7).uniform(-half, half, size=len(case.y))
    w.astype("<f8").tofile(os.path.join(out, "weights.f64"))
print(out, len(case.y), [int(np.unique(c).size) for c, _ in terms])
