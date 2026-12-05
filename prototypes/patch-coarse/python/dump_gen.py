"""Dump a design in the generic spike format.

python dump_gen.py gen <generator key> '<json kwargs>' <outdir>
python dump_gen.py akm <old panel dir> <outdir>          (w+wz, f+fz, y from dump.py)
Writes meta.txt ("K" then per term "intercept has_slope"), t{k}.u32, t{k}.slope.f64, resp.f64.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, "/Users/kristof/Projects/within")


def write(out, terms, resp):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "meta.txt"), "w") as fh:
        fh.write(f"{len(terms)}\n")
        for k, (codes, intercept, slope) in enumerate(terms):
            _, dense = np.unique(codes, return_inverse=True)
            dense.astype(np.uint32).tofile(os.path.join(out, f"t{k}.u32"))
            if slope is not None:
                np.asarray(slope, dtype=np.float64).tofile(
                    os.path.join(out, f"t{k}.slope.f64")
                )
            fh.write(f"{int(intercept)} {int(slope is not None)}\n")
    np.asarray(resp, dtype=np.float64).tofile(os.path.join(out, "resp.f64"))
    sizes = [int(np.unique(t[0]).size) for t in terms]
    print(f"{out}: N={len(resp)} levels={sizes}")


if sys.argv[1] == "gen":
    from benchmarks._problems import get_generator

    cats, _, y = get_generator(sys.argv[2])(**json.loads(sys.argv[3]))
    write(sys.argv[4], [(c, True, None) for c in cats], y)
else:
    src = sys.argv[2]
    rd = lambda n, dt: np.fromfile(os.path.join(src, n), dtype=dt)
    write(
        sys.argv[3],
        [
            (rd("w.u32", np.uint32), True, rd("wz.f64", np.float64)),
            (rd("f.u32", np.uint32), True, rd("fz.f64", np.float64)),
            (rd("y.u32", np.uint32), True, None),
        ],
        rd("resp.f64", np.float64),
    )
