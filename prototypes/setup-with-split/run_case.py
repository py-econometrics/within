"""One (version, case, config) run in a fresh process; prints one JSON line."""

import json
import re
import resource
import sys
import time

import numpy as np
import within

case, cfg, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
d = dict(np.load(case))

codes, y = d["codes"], d["y"]
w = d.get("weights")
slopes = {}
for k, v in d.items():
    if k.startswith("slope_"):
        _, t, _j = k.split("_")
        slopes.setdefault(int(t), []).append(v)


def design():
    if not slopes:
        return np.asfortranarray(codes)
    return [
        within.Effect(np.ascontiguousarray(codes[:, t]), True, slopes.get(t))
        for t in range(codes.shape[1])
    ]


kw = {}
if cfg.startswith("additive"):
    kw["preconditioner"] = within.PreconditionerConfig.Additive()
_m = re.search(r"tol(\d+)$", cfg)
if _m:
    kw["options"] = within.LsmrOptions(tol=10.0 ** -int(_m.group(1)))
if w is not None:
    kw["weights"] = w
batch = "Y" in d


def run():
    t = time.perf_counter()
    r = (
        within.solve_batch(design(), np.asfortranarray(d["Y"]), **kw)
        if batch
        else within.solve(design(), y, **kw)
    )
    return r, time.perf_counter() - t


rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
r, wall = run()
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0
walls = [wall]
err = None
for _ in range(2 if wall < 20 else 0):
    walls.append(run()[1])
e = np.asarray(r.demeaned)
# gauge-free optimality: max over columns of D of |D_j' W e| relative to |D_j' W y|
ww = w if w is not None else np.ones(len(y))


def opt(e, yv):
    num = den = 0.0
    for t in range(codes.shape[1]):
        for z in [None] + slopes.get(t, []):
            f = ww if z is None else ww * z
            num = max(num, np.abs(np.bincount(codes[:, t], weights=f * e)).max())
            den = max(den, np.abs(np.bincount(codes[:, t], weights=f * yv)).max())
    return num / den


if batch:
    opts = [opt(e[:, j], d["Y"][:, j]) for j in range(e.shape[1])]
    conv, iters, resid = list(r.converged), list(r.iterations), list(r.residual)
else:
    opts = [opt(e, y)]
    conv, iters, resid = [r.converged], [r.iterations], [r.residual]
name = case.rsplit("/", 1)[1][:-4]
np.save(f"{outdir}/{name}__{cfg}.npy", e.astype(np.float32) if e.size > 5e6 else e)
print(
    json.dumps(
        {
            "case": name,
            "cfg": cfg,
            "wall_best": min(walls),
            "wall_first": wall,
            "setup": r.time_setup,
            "peak_rss_mb": peak / 2**20,
            "converged": conv,
            "iterations": iters,
            "residual": resid,
            "opt": opts,
            "n_unident": len(r.unidentified),
        }
    ),
    flush=True,
)
