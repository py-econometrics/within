"""Write akm_slopes near-shared-year panels in the deflation bench's format.

python dump_defl.py <mobility design> <n_obs> <out.bin>
Format (read_panel in crates/within/src/system/deflation/tests.rs): n as u64, worker/firm/year u32,
wz/fz f64, little-endian; wz = year, fz = year + 1e-3 N(0,1), as the akm_slopes spec draws them.
"""

import sys

import numpy as np

sys.path.insert(0, "/Users/kristof/Projects/within")
from benchmarks.suites.akm_slopes import _LADDER, _SPECS, _mover_panel  # noqa: E402

design, n_obs, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
panel = _mover_panel(n_obs, _LADDER[design], 42)
rng = np.random.default_rng(42)
from benchmarks._problems import _make_response  # noqa: E402

_make_response(
    panel.codes, panel.n_levels, rng
)  # advance the stream as _slope_case does
wz, fz = dict(_SPECS)["near_shared_year"](panel, rng)
n = len(panel.year)
with open(out, "wb") as f:
    f.write(np.uint64(n).tobytes())
    for c in panel.codes:
        f.write(np.ascontiguousarray(c, dtype="<u4").tobytes())
    f.write(np.ascontiguousarray(wz[0], dtype="<f8").tobytes())
    f.write(np.ascontiguousarray(fz[0], dtype="<f8").tobytes())
print(out, n, [int(c.max()) + 1 for c in panel.codes])
