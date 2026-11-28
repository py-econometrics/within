# ruff: noqa
"""Additive Schwarz on S with exact local solves, three subdomain layouts, PCG iterations.
within's layout: each kept channel with each kept channel of another term (G's block), and each
kept channel complemented against one eliminated channel. Variants: complement each kept channel
against all eliminated channels jointly; one joint block over both firm channels."""

import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

path, how = sys.argv[1], sys.argv[2]
d = np.load(path)
wk, fm, yr = (d[f"codes_{i}"].astype(np.int64) for i in range(3))
n = len(wk)
nw, nf, ny = wk.max() + 1, fm.max() + 1, yr.max() + 1
if how == "file":
    xw, xf = d["slopes_0_0"], d["slopes_1_0"]
elif how == "indep":
    rng = np.random.default_rng(1)
    xw, xf = rng.standard_normal(n), rng.standard_normal(n)
else:
    xw = xf = None
rows = np.arange(n)


def centered(x, lev, nl):
    c = np.bincount(lev, minlength=nl).astype(float)
    return x - (np.bincount(lev, x, nl) / np.maximum(c, 1))[lev]


def col(vals, lev, nl):
    return sp.csr_matrix((vals, (rows, lev)), shape=(n, nl))


# channels: kept F1, Fz, Y; eliminated W1, Wz (slopes orthogonal to the intercept per level)
kept = {"F1": col(np.ones(n), fm, nf), "Y": col(np.ones(n), yr, ny)}
elim = {"W1": col(np.ones(n), wk, nw)}
if xf is not None:
    kept["Fz"] = col(centered(xf, fm, nf), fm, nf)
    elim["Wz"] = col(centered(xw, wk, nw), wk, nw)
order = [k for k in ("F1", "Fz", "Y") if k in kept]
term = {"F1": "F", "Fz": "F", "Y": "Y"}
off, o = {}, 0
for k in order:
    off[k] = o
    o += kept[k].shape[1]
N = o
K = sp.hstack([kept[k] for k in order]).tocsc()
E = sp.hstack(list(elim.values())).tocsc()
inv = lambda v: np.where(v > 1e-14 * v.max(), 1 / np.where(v > 0, v, 1), 0.0)
dE = inv(
    np.asarray(E.multiply(E).sum(0)).ravel()
)  # eliminated channels are orthogonal per level
KE = (K.T @ E).tocsr()
S = (K.T @ K - KE @ sp.diags(dE) @ KE.T).tocsr()
diagS = S.diagonal()
live = diagS > 1e-10 * np.asarray(K.multiply(K).sum(0)).ravel()


def idx(k):
    return np.arange(off[k], off[k] + kept[k].shape[1])


def gram_diag(M):
    return np.asarray(M.multiply(M).sum(0)).ravel()


def complement(k, cs):
    """kept channel k complemented against eliminated channels cs: D_k - sum_c G_kc D_c^-1 G_ck."""
    A = sp.diags(gram_diag(kept[k]))
    for c in cs:
        G = (kept[k].T @ elim[c]).tocsr()
        A = A - G @ sp.diags(inv(gram_diag(elim[c]))) @ G.T
    return idx(k), A


def kept_pair(a, b):
    """G's block on two kept channels of different terms."""
    G = (kept[a].T @ kept[b]).tocsr()
    A = sp.bmat(
        [[sp.diags(gram_diag(kept[a])), G], [G.T, sp.diags(gram_diag(kept[b]))]]
    )
    return np.concatenate([idx(a), idx(b)]), A


def joint_firm():
    """S's exact block on both firm channels (eliminated channels jointly)."""
    ks = [k for k in ("F1", "Fz") if k in kept]
    ii = np.concatenate([idx(k) for k in ks])
    return ii, S[ii][:, ii]


def layout(name):
    doms = []
    for i, a in enumerate(order):
        for b in order[i + 1 :]:
            if term[a] != term[b]:
                doms.append(kept_pair(a, b))
    if name == "within":
        doms += [complement(k, [c]) for k in order for c in elim]
    elif name == "joint-elim":
        doms += [complement(k, list(elim)) for k in order]
    elif name == "joint-firm":
        doms.append(joint_firm())
        doms += [complement("Y", list(elim))]
    return doms


def preconditioner(doms, pou):
    count = np.zeros(N)
    for ii, _ in doms:
        count[ii] += 1
    facs = []
    for ii, A in doms:
        A = sp.csc_matrix(A)
        dg = A.diagonal().copy()
        good = (dg > 1e-12 * dg.max()) & live[ii]
        A = A[good][:, good]
        A = A + 1e-10 * sp.diags(A.diagonal())
        w = 1 / np.sqrt(count[ii][good]) if pou else np.ones(good.sum())
        facs.append((ii[good], w, sla.splu(sp.csc_matrix(A))))

    def apply(r):
        z = np.zeros_like(r)
        for ii, w, lu in facs:
            z[ii] += w * lu.solve(w * r[ii])
        return z

    return apply


L = np.nonzero(live)[0]
SL = S[L][:, L].tocsr()
rng = np.random.default_rng(7)
b = SL @ rng.standard_normal(len(L))
print(f"{how}: kept={len(L)} channels={order} eliminated={list(elim)}")
for name in ("within", "joint-elim", "joint-firm"):
    doms = layout(name)
    Mf = preconditioner(doms, pou=(xf is None))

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
        maxiter=5000,
        callback=lambda _: it.__setitem__(0, it[0] + 1),
    )
    print(
        f"  {name:11s} subdomains={len(doms):2d} pcg_it={it[0]:5d} info={info} rel_res={np.linalg.norm(SL @ x - b) / np.linalg.norm(b):.1e}"
    )
