"""Dump the #619 akm_slopes panel (BENCH=1 path of sparse7.py) as raw little-endian arrays.

python dump.py <n_obs> <mobility> <ns|et> <outdir>
Writes w.u32 f.u32 y.u32 wz.f64 fz.f64 resp.f64 in caller order (effects [w, f, y]).
"""

import os
import sys

import numpy as np

SP = os.path.dirname(os.path.abspath(__file__))
n_obs, mobility, spec, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.environ["BENCH"] = "1"
src = open(os.path.join(SP, "sparse7.py")).read()
head = src[: src.index("def orth")]
seed = int(os.environ.get("PSEED", "42"))
head = head.replace(", 42)", f", {seed})").replace(
    "default_rng(42)", f"default_rng({seed})"
)
sys.argv = ["sparse7.py", n_obs, mobility, spec]
env = {"__name__": "dump"}
exec(compile(head, "sparse7_head", "exec"), env)
os.makedirs(out, exist_ok=True)
for name, arr, dt in (
    ("w", env["w"], np.uint32),
    ("f", env["f"], np.uint32),
    ("y", env["y"], np.uint32),
    ("wz", env["wz"], np.float64),
    ("fz", env["fz"], np.float64),
    ("resp", env["YBENCH"], np.float64),
):
    np.ascontiguousarray(arr, dtype=dt).tofile(
        os.path.join(
            out, f"{name}.{np.dtype(dt).name[0] + str(np.dtype(dt).itemsize * 8)}"
        )
    )
print(f"dumped N={env['N']} nw={env['nw']} nf={env['nf']} ny={env['ny']} to {out}")
