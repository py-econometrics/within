"""Write the hard cases of <overlay>/hard-cases.toml as batch-probe panels (raw binaries).

Usage: python hard_cases.py <within checkout> <out dir>. Each case is small (20k rows or fewer)
so the dev-profile probe runs it in seconds. Each also gets a `<name>-perm` twin whose response
columns are reversed: the relation `permute-columns` holds when every column's checksum is the
same in both, i.e. a column's result depends neither on its position nor on its siblings.
"""

import importlib.util
import os
import sys
from dataclasses import replace

import numpy as np

src, out = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location(
    "_problems", os.path.join(src, "benchmarks/_problems.py")
)
P = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = P
spec.loader.exec_module(P)


def panel(n_obs, design, seed):
    nw = max(1, n_obs // design.n_years)
    sized = replace(design, n_workers=nw, n_firms=max(2, nw // 2))
    rng = np.random.default_rng(seed)
    a = sized.simulate(rng)
    tenure = np.zeros((nw, sized.n_years))
    for t in range(1, sized.n_years):
        tenure[:, t] = (tenure[:, t - 1] + 1.0) * (a[:, t] == a[:, t - 1])
    cohort = rng.integers(0, 30, size=nw)
    wid = np.repeat(np.arange(nw), sized.n_years)
    yid = np.tile(np.arange(sized.n_years), nw)
    codes = [P._reindex(x).astype(np.uint32) for x in (wid, a.ravel(), yid)]
    year = yid.astype(np.float64)
    return codes, year, cohort[wid] + year, tenure.ravel(), rng


def response(codes, slopes, seed):
    nl = [int(c.max()) + 1 for c in codes]
    r = np.random.default_rng(seed)
    y = P._make_response(codes, nl, r)
    for f, ss in enumerate(slopes):
        for z in ss:
            y = y + z * (0.5 * r.standard_normal(nl[f]))[codes[f]]
    return y


def in_span(codes, slopes, seed):
    """D β exactly, no noise: the least-squares residual is 0."""
    r = np.random.default_rng(seed)
    y = np.zeros(len(codes[0]))
    for f, c in enumerate(codes):
        nl = int(c.max()) + 1
        y = y + r.standard_normal(nl)[c]
        for z in slopes[f] if f < len(slopes) else ():
            y = y + z * r.standard_normal(nl)[c]
    return y


def write(name, codes, ws, fs, ys, weights=None):
    for suffix, cols in (("", ys), ("-perm", ys[::-1])):
        d = os.path.join(out, name + suffix)
        os.makedirs(d, exist_ok=True)
        for i, c in enumerate(codes):
            c.tofile(os.path.join(d, f"codes{i}.u32"))
        for k, z in enumerate(ws):
            np.asarray(z, np.float64).tofile(os.path.join(d, f"wslope{k}.f64"))
        for k, z in enumerate(fs):
            np.asarray(z, np.float64).tofile(os.path.join(d, f"fslope{k}.f64"))
        if weights is not None:
            np.asarray(weights, np.float64).tofile(os.path.join(d, "weights.f64"))
        np.stack(cols).astype(np.float64).tofile(os.path.join(d, "ys.f64"))
    print(name, len(codes[0]), len(ys), flush=True)


sorting = P.AssortativeMobility(mobility=1.0, sorting=10_000.0)
slow = P.AssortativeMobility(mobility=0.001)

# mixed-batch: a hard column beside a zero one, one in D's span, and a constant.
codes, year, exper, ten, rng = panel(20_000, sorting, 7)
ws, fs = [year], [year + 1e-3 * rng.standard_normal(len(year))]
hard = response(codes, [ws, fs], 11)
write(
    "mixed-batch",
    codes,
    ws,
    fs,
    [hard, np.zeros_like(hard), in_span(codes, [ws, fs], 12), np.full_like(hard, 3.5)],
)

# duplicate-columns: the same column twice and once scaled by -3: a rank-deficient block.
write(
    "duplicate-columns",
    codes,
    ws,
    fs,
    [hard, hard.copy(), -3.0 * hard, response(codes, [ws, fs], 13)],
)

# extreme-scales: columns near overflow and underflow beside a unit one.
write("extreme-scales", codes, ws, fs, [1e150 * hard, hard, 1e-150 * hard])

# near-shared-tight: firm slope year + 1e-7 noise: near the exact shared kernel.
fs_tight = [year + 1e-7 * rng.standard_normal(len(year))]
write(
    "near-shared-tight",
    codes,
    ws,
    fs_tight,
    [response(codes, [ws, fs_tight], 20 + j) for j in range(3)],
)

# weighted-spread: weights over 12 decades.
w = 10.0 ** rng.uniform(-6, 6, size=len(year))
write(
    "weighted-spread",
    codes,
    ws,
    fs,
    [response(codes, [ws, fs], 30 + j) for j in range(3)],
    weights=w,
)

# disconnected: low mobility, experience/tenure slopes: many components, unidentified directions.
codes_d, year_d, exper_d, ten_d, _ = panel(20_000, slow, 9)
write(
    "disconnected",
    codes_d,
    [exper_d],
    [ten_d],
    [response(codes_d, [[exper_d], [ten_d]], 40 + j) for j in range(3)],
)

# singletons: every worker seen once (one year each): the eliminated term absorbs whole columns.
n = 5_000
r = np.random.default_rng(50)
codes_s = [
    np.arange(n, dtype=np.uint32),
    r.integers(0, 400, n).astype(np.uint32),
    r.integers(0, 10, n).astype(np.uint32),
]
codes_s = [P._reindex(c).astype(np.uint32) for c in codes_s]
write("singletons", codes_s, [], [], [response(codes_s, [], 51 + j) for j in range(3)])

# k13: thirteen columns: one pack of eight and a remainder of five.
write("k13", codes, ws, fs, [response(codes, [ws, fs], 60 + j) for j in range(13)])

# one-column: a batch of one.
write("one-column", codes, ws, fs, [hard])
