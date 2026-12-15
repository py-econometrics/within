"""Write AKM slope panels (akm_slopes' generator) and 8 RHS columns as raw binaries."""

import importlib.util
import os
import sys
from dataclasses import replace

import numpy as np

src, out, n_obs = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = importlib.util.spec_from_file_location(
    "_problems", os.path.join(src, "benchmarks/_problems.py")
)
P = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = P
spec.loader.exec_module(P)
CELLS = {
    "sorting1e4_near_shared": (
        P.AssortativeMobility(mobility=1.0, sorting=10_000.0),
        "near_shared",
    ),
    "mobility0.001_exp_tenure": (P.AssortativeMobility(mobility=0.001), "exp_tenure"),
    "mobility0.05_near_shared": (P.AssortativeMobility(mobility=0.05), "near_shared"),
    "mobility1_intercepts": (P.AssortativeMobility(mobility=1.0), "intercepts"),
}
for name, (design, slopes) in CELLS.items():
    d = os.path.join(out, f"{name}_{n_obs}")
    os.makedirs(d, exist_ok=True)
    nw = max(1, n_obs // design.n_years)
    sized = replace(design, n_workers=nw, n_firms=max(2, nw // 2))
    rng = np.random.default_rng(42)
    a = sized.simulate(rng)
    tenure = np.zeros((nw, sized.n_years))
    for t in range(1, sized.n_years):
        tenure[:, t] = (tenure[:, t - 1] + 1.0) * (a[:, t] == a[:, t - 1])
    cohort = rng.integers(0, 30, size=nw)
    wid = np.repeat(np.arange(nw), sized.n_years)
    yid = np.tile(np.arange(sized.n_years), nw)
    codes = [P._reindex(x).astype(np.uint32) for x in (wid, a.ravel(), yid)]
    year = yid.astype(np.float64)
    exper = cohort[wid] + year
    ten = tenure.ravel()
    if slopes == "near_shared":
        ws, fs = [year], [year + 1e-3 * rng.standard_normal(len(year))]
    elif slopes == "exp_tenure":
        ws, fs = [exper], [ten]
    else:
        ws, fs = [], []
    nl = [int(c.max()) + 1 for c in codes]
    ys = []
    for j in range(8):
        r = np.random.default_rng(1000 + j)
        y = P._make_response(codes, nl, r)
        for f, ss in ((0, ws), (1, fs)):
            for z in ss:
                y += z * (0.5 * r.standard_normal(nl[f]))[codes[f]]
        ys.append(y)
    for i, c in enumerate(codes):
        c.tofile(os.path.join(d, f"codes{i}.u32"))
    for k, z in enumerate(ws):
        np.asarray(z, np.float64).tofile(os.path.join(d, f"wslope{k}.f64"))
    for k, z in enumerate(fs):
        np.asarray(z, np.float64).tofile(os.path.join(d, f"fslope{k}.f64"))
    np.stack(ys).astype(np.float64).tofile(os.path.join(d, "ys.f64"))
    print(name, len(year), nl, flush=True)
