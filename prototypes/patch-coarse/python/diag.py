"""Slow modes of main's Schwarz map on the reduced system, dense.

python diag.py <n_obs> <mobility> <spec ns|et> [K]
Builds S in within's layout (firm intercepts, firm slopes, years), M from within's Additive
preconditioner (Preconditioner.apply), the eigenpairs of M S, and classifies the K slowest live modes by
where their energy ‖A_r v‖² sits (spells) and where their mass sits (firms).
"""

import os
import sys
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, "/Users/kristof/Projects/within")
from benchmarks._problems import AssortativeMobility, _reindex  # noqa: E402
from within import Effect, PreconditionerConfig, Solver  # noqa: E402

n_obs, mobility, spec = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
K = int(sys.argv[4]) if len(sys.argv) > 4 else 25
EPS = float(os.environ.get("EPS", "1e-3"))

# ---- panel: prototype/gen.py's DGP (seed 7, noise rng 11) ------------------------------------------
design = AssortativeMobility(mobility=mobility)
n_workers = max(1, n_obs // design.n_years)
sized = replace(design, n_workers=n_workers, n_firms=max(2, n_workers // 2))
rng = np.random.default_rng(7)
a = sized.simulate(rng)
tenure = np.zeros((n_workers, sized.n_years))
for t in range(1, sized.n_years):
    tenure[:, t] = (tenure[:, t - 1] + 1.0) * (a[:, t] == a[:, t - 1])
cohort = rng.integers(0, 30, size=n_workers)
wid = np.repeat(np.arange(n_workers), sized.n_years)
yid = np.tile(np.arange(sized.n_years), n_workers)
w, f, y = (_reindex(x).astype(np.int64) for x in (wid, a.ravel(), yid))
year = yid.astype(np.float64)
if spec == "ns":
    wz = year
    fz = year + EPS * np.random.default_rng(11).standard_normal(len(year))
else:
    wz, fz = cohort[wid] + year, tenure.ravel()
N, nw, nf, ny = len(w), w.max() + 1, f.max() + 1, y.max() + 1


def orth(codes, z):
    nl = codes.max() + 1
    cnt = np.bincount(codes, minlength=nl)
    mean = np.bincount(codes, z, nl) / cnt
    c = z - mean[codes]
    norm = np.sqrt(np.bincount(codes, c * c, nl))
    ok = norm > 1e-12 * np.maximum(1, np.abs(mean))
    scale = np.where(ok, 1 / np.where(ok, norm, 1), 0)
    return c * scale[codes]


uw, uf = orth(w, wz), orth(f, fz)
n = 2 * nf + ny
r = np.arange(N)
Dk = sp.csr_matrix(
    (np.r_[np.ones(N), uf, np.ones(N)], (np.r_[r, r, r], np.r_[f, nf + f, 2 * nf + y])),
    shape=(N, n),
)
De = sp.csr_matrix(
    (np.r_[np.ones(N), uw], (np.r_[r, r], np.r_[2 * w, 2 * w + 1])), shape=(N, 2 * nw)
)
de = np.asarray(De.multiply(De).sum(axis=0)).ravel()
dinv = np.where(de > 1e-12, 1 / np.where(de > 0, de, 1), 0)


def proj(v):
    return v - De @ (dinv * (De.T @ v))


Gke = (Dk.T @ De).tocsr()
S = (Dk.T @ Dk - Gke @ sp.diags(dinv) @ Gke.T).toarray()
S = (S + S.T) / 2

# ---- within's maps; layout check through the diagonal preconditioner -------------------------------
effects = [
    Effect(w.astype(np.uint32), True, [wz]),
    Effect(f.astype(np.uint32), True, [fz]),
    Effect(y.astype(np.uint32), True, None),
]
dmap = Solver(
    effects, preconditioner=PreconditionerConfig.Diagonal(), threads=4
).preconditioner
assert dmap.nrows == n, (dmap.nrows, n)
dw = dmap.apply(np.ones(n), threads=4)
d = np.diag(S)
live = d > 1e-12 * d.max()
err = np.max(np.abs(dw[live] * d[live] - 1))
print(
    f"=== n_obs {N} mobility {mobility} {spec}: workers {nw}, firms {nf}, unknowns {n}, live {live.sum()}; "
    f"layout check max|diag·M_diag − 1| = {err:.1e}",
    flush=True,
)
assert err < 1e-5, "layout or coordinates differ from within's"
smap = Solver(
    effects, preconditioner=PreconditionerConfig.Additive(), threads=4
).preconditioner
L = np.flatnonzero(live)
M = np.zeros((n, n))
E = np.eye(n)
for j in L:
    M[:, j] = smap.apply(np.ascontiguousarray(E[:, j]), threads=4)
ALPHA = float(os.environ.get("LEVELS", "0"))
if (
    ALPHA > 0
):  # additive level blocks: α·pinv(S_ll) per firm level (2×2 on its live channels), 1×1 per year
    for l in range(nf):
        c = [j for j in (l, nf + l) if live[j]]
        if c:
            M[np.ix_(c, c)] += ALPHA * np.linalg.pinv(
                S[np.ix_(c, c)], rcond=1e-13, hermitian=True
            )
    for j in range(2 * nf, n):
        if live[j]:
            M[j, j] += ALPHA / S[j, j]
    print(f"    level blocks α={ALPHA}")
M = M[np.ix_(L, L)]
asym = np.linalg.norm(M - M.T) / np.linalg.norm(M)
M = (M + M.T) / 2
lam, Q = np.linalg.eigh(M)
assert lam.min() > -1e-10 * lam.max(), lam.min()
R = Q * np.sqrt(np.maximum(lam, 0))  # M = R Rᵀ
H = R.T @ S[np.ix_(L, L)] @ R
theta, Yv = np.linalg.eigh((H + H.T) / 2)
V = np.zeros((n, len(L)))
V[L] = R @ Yv  # preconditioned eigenvectors in unknown space
tmax = theta.max()
null = theta < 1e-10 * tmax
print(
    f"    M asymmetry {asym:.1e}; θmax {tmax:.3f}; exact nulls {null.sum()}; "
    f"live θmin/θmax {theta[~null].min() / tmax:.2e}"
)
print(
    "    count θ/θmax <",
    "  ".join(
        f"{t:.0e}: {np.sum((theta < t * tmax) & ~null)}"
        for t in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1)
    ),
)

# ---- spells and their geometry ---------------------------------------------------------------------
brk = np.r_[True, (w[1:] != w[:-1]) | (f[1:] != f[:-1])]
sid = np.cumsum(brk) - 1
ns_ = sid[-1] + 1
slen = np.bincount(sid)
sw = w[brk]
nfirms_w = np.array([0] * nw)
np.add.at(nfirms_w, sw, 1)
s_mover = nfirms_w[sw] > 1
me, se = wz.mean(), max(wz.std(), 1e-12)
mf, sf = fz.mean(), max(fz.std(), 1e-12)
Rg = np.c_[np.ones(N), (wz - me) / se, np.ones(N), (fz - mf) / sf]
G = np.zeros((ns_, 4, 4))
np.add.at(G, sid, Rg[:, :, None] * Rg[:, None, :])
gev = np.linalg.eigvalsh(G)
rank = (gev > 1e-4 * gev[:, -1:]).sum(axis=1)
# Per-spell affine fit of fz on [1, wz]: relative residual.
Xw = np.c_[np.ones(N), wz]
A11, A12, A22 = (
    np.bincount(sid, minlength=ns_),
    np.bincount(sid, wz, ns_),
    np.bincount(sid, wz * wz, ns_),
)
b1, b2 = np.bincount(sid, fz, ns_), np.bincount(sid, wz * fz, ns_)
det = A11 * A22 - A12 * A12
okd = det > 1e-9 * np.maximum(A22 * A11, 1)
c1 = np.where(okd, (A11 * b2 - A12 * b1) / np.where(okd, det, 1), 0.0)
c0 = np.where(okd, (b1 - c1 * A12) / A11, b1 / A11)
delta = fz - c0[sid] - c1[sid] * wz
dspell = np.sqrt(np.bincount(sid, delta * delta, ns_))
fspell = np.sqrt(np.bincount(sid, (fz - (b1 / A11)[sid]) ** 2, ns_))
print(
    f"    spells {ns_}: length 1 {np.mean(slen == 1):.0%}, 2 {np.mean(slen == 2):.0%}, ≥3 {np.mean(slen >= 3):.0%}; "
    f"movers' spells {s_mover.mean():.0%}; rank(τ=1e-2) 1/2/3/4: {[int(np.sum(rank == k)) for k in (1, 2, 3, 4)]}"
)
print(
    f"    per-spell affine fit fz≈c0+c1·wz: c1 quantiles 10/50/90% {np.percentile(c1[okd], [10, 50, 90]).round(3)}, "
    f"c0 spread (std) {c0[okd].std():.2f}; global fit residual share "
    f"{np.linalg.norm(fz - np.polyval(np.polyfit(wz, fz, 1), wz)) / np.linalg.norm(fz - fz.mean()):.2e}"
)

# ---- the K slowest live modes ----------------------------------------------------------------------
Sll = np.array(
    [[[S[l, l], S[l, nf + l]], [S[l, nf + l], S[nf + l, nf + l]]] for l in range(nf)]
)
idx = np.flatnonzero(~null)[:K]
print(
    f"    {'k':>2} {'θ/θmax':>8} {'firms90':>7} {'top firm':>8} {'spells90':>8} {'len1':>5} {'len2':>5} "
    f"{'mover':>5} {'rank≤1':>6} {'λ2/λ1 med':>9} {'δ/‖fz‖ med':>10} {'year share':>10}"
)
for k, i in enumerate(idx):
    v = V[:, i]
    mass = v[:nf] ** 2 + v[nf : 2 * nf] ** 2
    order = np.argsort(mass)[::-1]
    cm = np.cumsum(mass[order]) / max(mass.sum(), 1e-300)
    firms90 = int(np.searchsorted(cm, 0.9) + 1)
    top = mass[order[0]] / max(mass.sum(), 1e-300)
    year_share = np.sum(v[2 * nf :] ** 2) / max(np.sum(v**2), 1e-300)
    res = proj(Dk @ v)
    e_s = np.bincount(sid, res * res, ns_)
    so = np.argsort(e_s)[::-1]
    ce = np.cumsum(e_s[so]) / max(e_s.sum(), 1e-300)
    t90 = so[: int(np.searchsorted(ce, 0.9) + 1)]
    wgt = e_s[t90] / e_s[t90].sum()
    l21 = gev[t90, -2] / gev[t90, -1]
    print(
        f"    {k:>2} {theta[i] / tmax:8.1e} {firms90:7d} {top:8.2f} {len(t90):8d} "
        f"{np.sum(wgt * (slen[t90] == 1)):5.2f} {np.sum(wgt * (slen[t90] == 2)):5.2f} "
        f"{np.sum(wgt * s_mover[t90]):5.2f} {np.sum(wgt * (rank[t90] <= 1)):6.2f} "
        f"{np.median(l21):9.1e} {np.median(dspell[t90] / np.maximum(fspell[t90], 1e-300)):10.1e} {year_share:10.2f}"
    )
    if top > 0.9:
        ev = np.linalg.eigvalsh(Sll[order[0]])
        l = order[0]
        rows = np.flatnonzero(f == l)
        print(
            f"       single firm {l}: rows {len(rows)}, spells {len(np.unique(sid[rows]))}, "
            f"S_ll eig ratio {ev[0] / ev[1]:.1e}, intercept/slope mix {abs(v[l]) / max(np.hypot(v[l], v[nf + l]), 1e-300):.2f}"
        )
np.savez(
    f"{os.path.dirname(__file__)}/diag_{N}_{mobility}_{spec}.npz",
    theta=theta,
    null=null,
)
