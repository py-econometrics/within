# ruff: noqa
"""Sorted 250k: (1) Neumann orders of the two-block split level(+year) | trend of S, exact blocks;
(2) within's layout with and without same-term pairs, slopes orthogonalized per level or raw. PCG iterations."""

import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

path, how, basis = sys.argv[1], sys.argv[2], sys.argv[3]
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


def centered(x, lev, nl):
    c = np.bincount(lev, minlength=nl).astype(float)
    return x - (np.bincount(lev, x, nl) / np.maximum(c, 1))[lev]


prep = (
    (lambda x, lev, nl: centered(x, lev, nl))
    if basis == "orth"
    else (lambda x, lev, nl: x)
)
col = lambda v, lev, nl: sp.csr_matrix((v, (rows, lev)), shape=(n, nl))
kept = {
    "F1": col(np.ones(n), fm, nf),
    "Fz": col(prep(xf, fm, nf), fm, nf),
    "Y": col(np.ones(n), yr, ny),
}
elim = {"W1": col(np.ones(n), wk, nw), "Wz": col(prep(xw, wk, nw), wk, nw)}
order = ["F1", "Fz", "Y"]
term = {"F1": "F", "Fz": "F", "Y": "Y"}
off = {"F1": 0, "Fz": nf, "Y": 2 * nf}
N = 2 * nf + ny
idx = lambda k: np.arange(off[k], off[k] + kept[k].shape[1])
K = sp.hstack([kept[k] for k in order]).tocsc()
# exact elimination of the worker (intercept + slope) per worker: orthonormal basis of its two columns
Wc = centered(xw, wk, nw)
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


# two-block split of S: level+year | trend
b1 = np.concatenate([idx("F1"), idx("Y")])
b2 = idx("Fz")
f1, f2 = lu_of(b1, S[b1][:, b1]), lu_of(b2, S[b2][:, b2])


def Dinv(r):
    z = np.zeros_like(r)
    for ii, lu in (f1, f2):
        z[ii] = lu.solve(r[ii])
    return z


Sb = S.copy().tolil()
O = (
    S
    - sp.block_diag([S[b1][:, b1], S[b2][:, b2]], format="csr")[
        np.argsort(np.concatenate([b1, b2]))
    ][:, np.argsort(np.concatenate([b1, b2]))]
)


def neumann(k):
    def apply(r):
        z = Dinv(r)
        out = z.copy()
        for _ in range(k):
            z = -Dinv(O @ z)
            out += z
        return out

    return apply


L = np.nonzero(live)[0]
SL = S[L][:, L].tocsr()
b = SL @ np.random.default_rng(7).standard_normal(len(L))


def pcg(Mf):
    def Mv(r):
        full = np.zeros(N)
        full[L] = r
        return Mf(full)[L]

    it = [0]
    x, info = sla.cg(
        SL,
        b,
        M=sla.LinearOperator(SL.shape, Mv),
        rtol=1e-8,
        maxiter=1000,
        callback=lambda _: it.__setitem__(0, it[0] + 1),
    )
    return f"{it[0]:5d}{'' if info == 0 else ' (no conv, res %.1e)' % (np.linalg.norm(SL @ x - b) / np.linalg.norm(b))}"


# gamma: largest cosine between the two blocks in S's geometry, from D^-1 S's extreme eigenvalues (1 +- gamma)
def DSv(r):
    full = np.zeros(N)
    full[L] = SL @ r
    return Dinv(full)[L]


v = np.random.default_rng(3).standard_normal(len(L))
for _ in range(150):
    w = DSv(v)
    top = np.linalg.norm(w) / np.linalg.norm(v)
    v = w / np.linalg.norm(w)
print(f"{how} {basis}: gamma >= {top - 1:.6f} (150 power steps)", flush=True)
within = [
    gpair(a, bb)
    for i, a in enumerate(order)
    for bb in order[i + 1 :]
    if term[a] != term[bb]
] + [complement(k, c) for k in order for c in elim]
same = [gpair("F1", "Fz")]
print("  within layout             ", pcg(additive(within)), flush=True)
print("  within + same-term pairs  ", pcg(additive(within + same)), flush=True)
for k in (0, 1, 3, 7):
    print(f"  Neumann order {k}           ", pcg(neumann(k)), flush=True)
print(
    "  exact joint firm block    ",
    pcg(
        additive(
            [
                (
                    np.concatenate([idx("F1"), idx("Fz")]),
                    S[np.concatenate([idx("F1"), idx("Fz")])][
                        :, np.concatenate([idx("F1"), idx("Fz")])
                    ],
                ),
                (idx("Y"), S[idx("Y")][:, idx("Y")]),
            ]
        )
    ),
)
