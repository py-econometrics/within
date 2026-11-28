# ruff: noqa
"""Sorted 250k: slope basis x - a*mean_level(x) per side (a=1 orthogonal, a=0 raw), within's Schwarz layout
with/without same-term pairs, with/without a coarse space of per-component gauges per channel + year units,
in within's two-level form (I-QS) B (I-SQ) + Q. PCG on S with exact local solves."""

import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.sparse.csgraph import connected_components

path, how, af, aw = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
d = np.load(path)
wk, fm, yr = (d[f"codes_{i}"].astype(np.int64) for i in range(3))
n = len(wk)
nw, nf, ny = wk.max() + 1, fm.max() + 1, yr.max() + 1
if how == "file":
    xw, xf = d["slopes_0_0"], d["slopes_1_0"]
else:
    rng = np.random.default_rng(1)
    xw, xf = rng.standard_normal(n), rng.standard_normal(n)
rows = np.arange(n)
mean = lambda x, lev, nl: (
    np.bincount(lev, x, nl) / np.maximum(np.bincount(lev, minlength=nl), 1)
)[lev]
col = lambda v, lev, nl: sp.csr_matrix((v, (rows, lev)), shape=(n, nl))
kept = {
    "F1": col(np.ones(n), fm, nf),
    "Fz": col(xf - af * mean(xf, fm, nf), fm, nf),
    "Y": col(np.ones(n), yr, ny),
}
elim = {"W1": col(np.ones(n), wk, nw), "Wz": col(xw - aw * mean(xw, wk, nw), wk, nw)}
order = ["F1", "Fz", "Y"]
term = {"F1": "F", "Fz": "F", "Y": "Y"}
off = {"F1": 0, "Fz": nf, "Y": 2 * nf}
N = 2 * nf + ny
idx = lambda k: np.arange(off[k], off[k] + kept[k].shape[1])
K = sp.hstack([kept[k] for k in order]).tocsc()
Wc = xw - mean(xw, wk, nw)
nz = np.bincount(wk, Wc * Wc, nw)
Q = sp.hstack(
    [
        col(1 / np.sqrt(np.bincount(wk, minlength=nw))[wk], wk, nw),
        col(
            np.where(nz[wk] > 1e-12, Wc / np.sqrt(np.maximum(nz[wk], 1e-300)), 0),
            wk,
            nw,
        ),
    ]
).tocsc()
KQ = (K.T @ Q).tocsr()
S = (K.T @ K - KQ @ KQ.T).tocsr()
gd = lambda M: np.asarray(M.multiply(M).sum(0)).ravel()
live = S.diagonal() > 1e-10 * gd(K)
inv = lambda v: np.where(v > 1e-14 * v.max(), 1 / np.where(v > 0, v, 1), 0.0)


def complement(k, c):
    G = (kept[k].T @ elim[c]).tocsr()
    return idx(k), sp.diags(gd(kept[k])) - G @ sp.diags(inv(gd(elim[c]))) @ G.T


def gpair(a, b):
    G = (kept[a].T @ kept[b]).tocsr()
    return np.concatenate([idx(a), idx(b)]), sp.bmat(
        [[sp.diags(gd(kept[a])), G], [G.T, sp.diags(gd(kept[b]))]]
    )


def lu_of(ii, A):
    A = sp.csc_matrix(A)
    dg = A.diagonal()
    good = (dg > 1e-12 * dg.max()) & live[ii]
    A = A[good][:, good]
    return ii[good], sla.splu(sp.csc_matrix(A + 1e-10 * sp.diags(A.diagonal())))


def additive(doms):
    facs = [lu_of(ii, A) for ii, A in doms]

    def apply(r):
        z = np.zeros_like(r)
        for ii, lu in facs:
            z[ii] += lu.solve(r[ii])
        return z

    return apply


L = np.nonzero(live)[0]
SL = S[L][:, L].tocsr()
# coarse space: aggregates of firms by connection strength in S's level block (two greedy passes),
# one column per aggregate and firm channel, plus year units
theta = float(sys.argv[5])
A = S[:nf][:, :nf].tocsr()
dg = A.diagonal()
Sn = (
    sp.diags(1 / np.sqrt(np.maximum(dg, 1e-300)))
    @ abs(A - sp.diags(dg))
    @ sp.diags(1 / np.sqrt(np.maximum(dg, 1e-300)))
)
Sn = Sn.tocsr()
Sn.data[Sn.data < theta] = 0
Sn.eliminate_zeros()
agg_of = -np.ones(nf, dtype=np.int64)
na = 0
for i in np.argsort(-np.diff(Sn.indptr)):
    nb = Sn.indices[Sn.indptr[i] : Sn.indptr[i + 1]]
    if agg_of[i] < 0 and np.all(agg_of[nb] < 0):
        agg_of[i] = na
        agg_of[nb] = na
        na += 1
for i in np.nonzero(agg_of < 0)[0]:
    nb = Sn.indices[Sn.indptr[i] : Sn.indptr[i + 1]]
    wts = Sn.data[Sn.indptr[i] : Sn.indptr[i + 1]]
    ok = agg_of[nb] >= 0
    if ok.any():
        agg_of[i] = agg_of[nb[ok][np.argmax(wts[ok])]]
    else:
        agg_of[i] = na
        na += 1
ncomp = na
cols = []
for ch in ("F1", "Fz"):
    for c in range(na):
        z = np.zeros(N)
        z[off[ch] + np.nonzero(agg_of == c)[0]] = 1
        cols.append(z)
for y in range(ny):
    z = np.zeros(N)
    z[off["Y"] + y] = 1
    cols.append(z)
Z = np.array(cols).T[L]
SZ = SL @ Z
E = Z.T @ SZ
w, V = np.linalg.eigh(E)
keep = w > 1e-12 * w.max()
Einv = (V[:, keep] / w[keep]) @ V[:, keep].T
Qa = lambda r: Z @ (Einv @ (Z.T @ r))
b = SL @ np.random.default_rng(7).standard_normal(len(L))


def pcg(Mf, coarse):
    def B(r):
        full = np.zeros(N)
        full[L] = r
        return Mf(full)[L]

    if coarse:

        def Mv(r):
            t = r - SL @ Qa(r)  # (I - S Q) r
            u = B(t)
            return u - Qa(SL @ u) + Qa(r)  # (I - Q S) u + Q r
    else:
        Mv = B
    it = [0]
    x, info = sla.cg(
        SL,
        b,
        M=sla.LinearOperator(SL.shape, Mv),
        rtol=1e-8,
        maxiter=1000,
        callback=lambda _: it.__setitem__(0, it[0] + 1),
    )
    return f"{it[0]}" if info == 0 else f">1000"


within = [
    gpair(a, bb)
    for i, a in enumerate(order)
    for bb in order[i + 1 :]
    if term[a] != term[bb]
] + [complement(k, c) for k in order for c in elim]
same = [gpair("F1", "Fz")]
res = []
for name, doms in (("schwarz", within), ("schwarz+pairs", within + same)):
    M = additive(doms)
    res.append(f"{name}={pcg(M, False)} {name}+coarse={pcg(M, True)}")
print(
    f"{how} firm_a={af} worker_a={aw} aggregates={ncomp} theta={theta} coarse_cols={Z.shape[1]} rankE={keep.sum()} | "
    + " | ".join(res),
    flush=True,
)
