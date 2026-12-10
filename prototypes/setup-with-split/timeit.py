import json
import sys
import time
import warnings

import numpy as np
import within

warnings.filterwarnings("ignore")

case, cfg = sys.argv[1], sys.argv[2]
d = dict(np.load(case))
codes = d["codes"]
y = d["y"]
w = d.get("weights")
slopes = {}
for k, v in d.items():
    if k.startswith("slope_"):
        _, t, _j = k.split("_")
        slopes.setdefault(int(t), []).append(v)
des = (
    (lambda: np.asfortranarray(codes))
    if not slopes
    else (
        lambda: [
            within.Effect(np.ascontiguousarray(codes[:, t]), True, slopes.get(t))
            for t in range(codes.shape[1])
        ]
    )
)
P = within.PreconditionerConfig
kw = {"weights": w} if w is not None else {}
if cfg == "additive":
    kw["preconditioner"] = P.Additive()
if cfg == "diag":
    kw["preconditioner"] = P.Diagonal()
setups, totals = [], []
for _ in range(3):
    t = time.perf_counter()
    r = within.solve(des(), y, **kw)
    totals.append(time.perf_counter() - t)
    setups.append(r.time_setup)
print(
    json.dumps(
        {
            "case": case.rsplit("/", 1)[1][:-4],
            "cfg": cfg,
            "setup": min(setups),
            "total": min(totals),
            "it": r.iterations,
        }
    )
)
