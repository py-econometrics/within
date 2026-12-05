"""One cover + coarse spaces, dense, on main's Schwarz.

python diag2.py <n_obs> <mobility> <spec ns|et>
V0 main's Schwarz; V1 + level domains in one PoU cover; V2 V1 + map-aware local spectral coarse space;
V3 V1 + element-only local spectral coarse space; V4 V1 + the brief's structural columns (ns only).
Coarse spaces enter through the balanced two-level map M_bal = Q + (I − QS) M (I − SQ), Q = Z (ZᵀSZ)⁺ Zᵀ.
"""

import os
import sys
import time
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, "/Users/kristof/Projects/within")
from benchmarks._problems import AssortativeMobility, _reindex  # noqa: E402
from within import Effect, PreconditionerConfig, Solver  # noqa: E402

n_obs, mobility, spec = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
EPS = float(os.environ.get("EPS", "1e-3"))
TAUS = [float(t) for t in os.environ.get("TAUS", "1e-4,1e-3,1e-2").split(",")]
T0 = time.time()

# ---- panel (prototype/gen.py's DGP) and S in within's layout ---------------------------------------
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
    wz, fz = year, year + EPS * np.random.default_rng(11).standard_normal(len(year))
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
    return c * scale[codes], mean, np.where(ok, norm, 0)


uw, _, _ = orth(w, wz)
uf, fmean, fnorm = orth(f, fz)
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
d = np.diag(S)
live = d > 1e-12 * d.max()
L = np.flatnonzero(live)
yv = np.modf(np.arange(N) * 0.6180339887)[0] * 2.0 - 1.0 + 0.3 * wz - 0.2 * fz
b = Dk.T @ proj(yv)
b[~live] = 0

effects = [
    Effect(w.astype(np.uint32), True, [wz]),
    Effect(f.astype(np.uint32), True, [fz]),
    Effect(y.astype(np.uint32), True, None),
]
smap = Solver(
    effects, preconditioner=PreconditionerConfig.Additive(), threads=4
).preconditioner
assert smap.nrows == n
M0 = np.zeros((n, n))
E = np.eye(n)
for j in L:
    M0[:, j] = smap.apply(np.ascontiguousarray(E[:, j]), threads=4)
M0 = (M0 + M0.T) / 2
M0[~live] = 0
M0[:, ~live] = 0
print(
    f"=== n_obs {N} mobility {mobility} {spec}: firms {nf}, unknowns {n}, live {live.sum()}  ({time.time() - T0:.0f}s)",
    flush=True,
)

# ---- V1: level domains in one cover. Pair domains cover a firm channel 3× (year pair + 2 complements
# with e's channels) and a year 4×; one level domain more each: D = 1/√(c+1) replaces 1/√c.
c = np.r_[np.full(2 * nf, 3.0), np.full(ny, 4.0)]
Lb = np.zeros((n, n))
for l in range(nf):
    cc = [j for j in (l, nf + l) if live[j]]
    if cc:
        Lb[np.ix_(cc, cc)] = np.linalg.pinv(
            S[np.ix_(cc, cc)], rcond=1e-13, hermitian=True
        )
for j in range(2 * nf, n):
    if live[j]:
        Lb[j, j] = 1 / S[j, j]
sc = np.sqrt(c / (c + 1))
wl = 1 / np.sqrt(c + 1)
M1 = sc[:, None] * M0 * sc[None, :] + wl[:, None] * Lb * wl[None, :]


def spectrum(Mx):
    Ml = Mx[np.ix_(L, L)]
    lam, Q = np.linalg.eigh((Ml + Ml.T) / 2)
    R = Q * np.sqrt(np.maximum(lam, 0))
    H = R.T @ S[np.ix_(L, L)] @ R
    return np.linalg.eigvalsh((H + H.T) / 2)


def counts(theta, skip):
    """Tiny-mode counts relative to θmax, past the `skip` smallest (exact nulls / coarse directions)."""
    tmax = theta.max()
    live_t = np.sort(theta)[skip:]
    return (
        tmax,
        live_t.min() / tmax,
        [int(np.sum(live_t < t * tmax)) for t in (1e-6, 1e-4, 1e-3, 1e-2)],
    )


def pcg(Mx, maxit=3000):
    x = np.zeros(n)
    rr = b.copy()
    z = Mx @ rr
    p, rz, nb = z.copy(), rr @ z, np.linalg.norm(b)
    hits = {}
    for it in range(1, maxit + 1):
        q = S @ p
        al = rz / (p @ q)
        x += al * p
        rr -= al * q
        rel = np.linalg.norm(rr) / nb
        for t in (1e-5, 1e-6, 1e-7, 1e-8):
            if rel <= t and t not in hits:
                hits[t] = it
        if rel <= 1e-8:
            break
        z = Mx @ rr
        rz, old = rr @ z, rz
        p = z + (rz / old) * p
    return " / ".join(str(hits.get(t, f">{maxit}")) for t in (1e-5, 1e-6, 1e-7, 1e-8))


def balanced(Mx, Z):
    """Q + (I − QS) M (I − SQ), Q = Z (ZᵀSZ)⁺ Zᵀ; Z's columns orthonormalized and rank-cut."""
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    Z = U[:, s > 1e-8 * s[0]]
    S0 = Z.T @ S @ Z
    ev, evec = np.linalg.eigh((S0 + S0.T) / 2)
    ok = ev > 1e-12 * ev.max()
    Q = Z @ ((evec[:, ok] / ev[ok]) @ evec[:, ok].T) @ Z.T
    IQS = np.eye(n) - Q @ S
    Mb = Q + IQS @ Mx @ IQS.T
    return (Mb + Mb.T) / 2, Z.shape[1]


def report(name, Mx, ncoarse=0):
    th = spectrum(Mx)
    nul = int(np.sum(th < 1e-10 * th.max()))
    tmax, tmin, cnt = counts(th, nul)
    print(
        f"    {name:<34} coarse {ncoarse:5d}  θmax {tmax:5.2f}  θmin/θmax {tmin:8.1e}  "
        f"<1e-6/1e-4/1e-3/1e-2: {cnt}  PCG 1e-5/6/7/8: {pcg(Mx)}  ({time.time() - T0:.0f}s)",
        flush=True,
    )


if os.environ.get("V0", "0") == "1":
    report("V0 Schwarz", M0)
report("V1 Schwarz + level domains (PoU)", M1)

# ---- firm graph and hop balls ---------------------------------------------------------------------
wstart = np.searchsorted(w, np.arange(nw + 1))
firms_of_w = [np.unique(f[wstart[k] : wstart[k + 1]]) for k in range(nw)]
nbr = [set() for _ in range(nf)]
for fs in firms_of_w:
    for g in fs:
        nbr[g].update(fs.tolist())
for g in range(nf):
    nbr[g].discard(g)
tmax1 = spectrum(M1).max()
MAXFIRMS = int(os.environ.get("MAXFIRMS", "600"))


def ball(g, radius):
    dist, frontier = {g: 0}, [g]
    for h in range(1, radius + 1):
        nxt = []
        for x in frontier:
            for z in nbr[x]:
                if z not in dist:
                    dist[z] = h
                    nxt.append(z)
        frontier = nxt
        if len(dist) > MAXFIRMS:
            break
    return dist


def dofs(firms):
    idx = np.r_[firms, nf + firms]
    return idx[live[idx]]


# ---- within's pair operators, rebuilt exactly: G's block on two kept channels, or G's block of a kept
# channel with one of e's complemented onto the kept one. FI/FS firm intercept/slope, Y years.
G = (Dk.T @ Dk).tocsr()
chan = {"FI": np.arange(nf), "FS": nf + np.arange(nf), "Y": 2 * nf + np.arange(ny)}
ecol = {"WI": 2 * np.arange(nw), "WS": 2 * np.arange(nw) + 1}
pairs = []  # (global indices, sparse matrix)
for q in ("FI", "FS"):
    ix = np.r_[chan[q], chan["Y"]]
    pairs.append((ix, G[ix][:, ix].tocsr()))
for q in ("FI", "FS", "Y"):
    for cname, cc in ecol.items():
        Gqc = (Dk[:, chan[q]].T @ De[:, cc]).tocsr()
        gcc = np.asarray(De[:, cc].multiply(De[:, cc]).sum(axis=0)).ravel()
        gi = np.where(gcc > 1e-12, 1 / np.where(gcc > 0, gcc, 1), 0)
        A = (sp.diags(G.diagonal()[chan[q]]) - Gqc @ sp.diags(gi) @ Gqc.T).tocsr()
        pairs.append((chan[q], A))
Wpou = 1 / np.sqrt(c)


def pair_map(restrict=None):
    """Σ_p W A_p⁺ W, exact pseudo-inverses; with `restrict`, each A_p cut to those global dofs (Dirichlet)."""
    keep = None if restrict is None else set(restrict.tolist())
    out = np.zeros((n, n)) if restrict is None else None
    pos = None if restrict is None else {j: i for i, j in enumerate(restrict)}
    loc = None if restrict is None else np.zeros((len(restrict), len(restrict)))
    for ix, A in pairs:
        sel = (
            np.arange(len(ix))
            if keep is None
            else np.array([i for i, j in enumerate(ix) if j in keep and live[j]], int)
        )
        if keep is None:
            sel = sel[live[ix]]
        if len(sel) == 0:
            continue
        Ad = A[sel][:, sel].toarray()
        Ai = np.linalg.pinv((Ad + Ad.T) / 2, rcond=1e-12, hermitian=True)
        g = ix[sel]
        if keep is None:
            out[np.ix_(g, g)] += Wpou[g][:, None] * Ai * Wpou[g][None, :]
        else:
            li = [pos[j] for j in g]
            loc[np.ix_(li, li)] += Wpou[g][:, None] * Ai * Wpou[g][None, :]
    return out if keep is None else loc


Mx = pair_map()
rel = np.linalg.norm(Mx[np.ix_(L, L)] - M0[np.ix_(L, L)]) / np.linalg.norm(
    M0[np.ix_(L, L)]
)
report(f"check: exact pair inverses (‖M−M0‖/‖M0‖ {rel:.2f})", Mx)


def local_M(ix, surrogate):
    if not surrogate:
        return M1[np.ix_(ix, ix)]
    Mp = pair_map(restrict=ix)
    Ml = Lb[np.ix_(ix, ix)]
    return (
        sc[ix][:, None] * Mp * sc[ix][None, :] + wl[ix][:, None] * Ml * wl[ix][None, :]
    )


def candidates(dist, tau, surrogate):
    firms = np.array(sorted(dist))
    ix = dofs(firms)
    if len(ix) == 0:
        return []
    Mw = local_M(ix, surrogate)
    lam, Qm = np.linalg.eigh((Mw + Mw.T) / 2)
    R = Qm * np.sqrt(np.maximum(lam, 0))
    th, Yv = np.linalg.eigh(R.T @ S[np.ix_(ix, ix)] @ R)
    V = R @ Yv
    sel = np.flatnonzero((th < tau * tmax1) & (th > 1e-10 * tmax1))
    radius = max(dist.values())
    ring = np.array([dist[g] == radius and radius > 0 for g in firms])
    out = []
    for k in sel:
        v = np.zeros(n)
        v[ix] = V[:, k] / np.linalg.norm(V[:, k])
        mass = v[firms] ** 2 + v[nf + firms] ** 2
        out.append(
            (v, int(firms[np.argmax(mass)]), mass[ring].sum() / max(mass.sum(), 1e-300))
        )
    return out


def local_space(tau, surrogate, radius=1, adaptive=False, edge_tol=1e-2, max_radius=4):
    by_owner, grown, sizes = {}, 0, []
    for g in range(nf):
        r_ = radius
        dist = ball(g, r_)
        cand = candidates(dist, tau, surrogate)
        while (
            adaptive
            and cand
            and max(e for _, _, e in cand) > edge_tol
            and r_ < max_radius
            and len(dist) <= MAXFIRMS
        ):
            r_ += 1
            dist = ball(g, r_)
            cand = candidates(dist, tau, surrogate)
            grown += 1
        sizes.append(len(dist))
        for v, owner, _ in cand:
            by_owner.setdefault(owner, []).append(v)
    cols = []
    for vs in (
        by_owner.values()
    ):  # one mode found in several windows: merge near-parallel copies
        U, s_, _ = np.linalg.svd(np.array(vs).T, full_matrices=False)
        cols.append(U[:, s_ > 0.1 * s_[0]])
    Z = np.hstack(cols) if cols else np.zeros((n, 0))
    return Z, grown, int(np.max(sizes)), float(np.mean(sizes))


Zy = np.zeros((n, ny))
for j in range(ny):
    if live[2 * nf + j]:
        Zy[2 * nf + j, j] = 1.0
for tau in TAUS:
    for surrogate in (False, True):
        for label, kw in (
            ("2-hop", dict(radius=2)),
            ("adaptive", dict(radius=1, adaptive=True)),
        ):
            Zl, grown, smax, smean = local_space(tau, surrogate, **kw)
            Mb, k = balanced(M1, np.c_[Zl, Zy])
            report(
                f"{'surrogate' if surrogate else 'exact M'} {label} τ={tau:.0e} (grew {grown}, firms {smean:.0f}/{smax})",
                Mb,
                k,
            )
