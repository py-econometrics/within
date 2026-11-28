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
y = d["y"]
yr = y - Q @ (Q.T @ y)  # the response with the worker eliminated
KL = K[:, L].tocsc()
b_real = KL.T @ yr
b_rand = SL @ np.random.default_rng(7).standard_normal(len(L))
normA = np.sqrt(sla.eigsh(SL, k=1, which="LA", return_eigenvectors=False)[0])


def pcg(Mf, b, lsmr_stop):
    def Mv(r):
        full = np.zeros(N)
        full[L] = r
        return Mf(full)[L]

    x = np.zeros(len(L))
    r = b.copy()
    z = Mv(r)
    p = z.copy()
    rz = r @ z
    for it in range(1, 3001):
        Sp = SL @ p
        a = rz / (p @ Sp)
        x += a * p
        r -= a * Sp
        if lsmr_stop:
            data_res = yr - (KL @ x - Q @ (Q.T @ (KL @ x)))
            if np.linalg.norm(r) <= 1e-8 * normA * np.linalg.norm(data_res):
                return it
        elif np.linalg.norm(r) <= 1e-8 * np.linalg.norm(b):
            return it
        z = Mv(r)
        rz2 = r @ z
        p = z + (rz2 / rz) * p
        rz = rz2
    return ">3000"


within = [
    gpair(a, bb)
    for i, a in enumerate(order)
    for bb in order[i + 1 :]
    if term[a] != term[bb]
] + [complement(k, c) for k in order for c in elim]
same = [gpair("F1", "Fz")]
within = [
    gpair(a, bb)
    for i, a in enumerate(order)
    for bb in order[i + 1 :]
    if term[a] != term[bb]
] + [complement(k, c) for k in order for c in elim]
doms = within + ([gpair("F1", "Fz")] if af == 0 else [])
M = additive(doms)
print(
    f"{how} basis={'raw+pairs' if af == 0 else 'orth'}: strict, random rhs = {pcg(M, b_rand, False)}; LSMR stop, real y = {pcg(M, b_real, True)}",
    flush=True,
)
