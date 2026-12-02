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


report("V0 Schwarz", M0)
report("V1 Schwarz + level domains (PoU)", M1)

# ---- windows: a firm and the firms its workers touch ---------------------------------------------
wstart = np.searchsorted(w, np.arange(nw + 1))  # rows are worker-major
firms_of_w = [np.unique(f[wstart[k] : wstart[k + 1]]) for k in range(nw)]
workers_of_f = [[] for _ in range(nf)]
for k, fs in enumerate(firms_of_w):
    for g in fs:
        workers_of_f[g].append(k)
nbr = [set() for _ in range(nf)]
for fs in firms_of_w:
    for g in fs:
        nbr[g].update(fs.tolist())
win = [np.array(sorted(nbr[g])) for g in range(nf)]
deg = np.array([len(x) - 1 for x in win])
print(
    f"    windows: firms per window median {np.median(deg) + 1:.0f}, max {deg.max() + 1}",
    flush=True,
)


def dofs(firms):
    idx = np.r_[firms, nf + firms]
    return idx[live[idx]]


def element(k):
    """Worker k's element matrix on its firms' channels: A_wᵀ (I − P_w) A_w, firm columns only."""
    rows = np.arange(wstart[k], wstart[k + 1])
    fs = firms_of_w[k]
    cols = np.r_[fs, nf + fs]
    X = Dk[rows][:, cols].toarray()
    Ew = np.c_[np.ones(len(rows)), uw[rows]]
    Pw = Ew @ np.linalg.pinv(Ew.T @ Ew) @ Ew.T
    return cols, X.T @ (X - Pw @ X)


elements = [element(k) for k in range(nw)]


def owned(firms, v):
    """Keep a window's vector only in the window of the firm holding most of its mass (dedupe)."""
    mass = np.zeros(len(firms))
    pos = {g: i for i, g in enumerate(firms)}
    for g in firms:
        mass[pos[g]] = (v[g] ** 2 if live[g] else 0) + (
            v[nf + g] ** 2 if live[nf + g] else 0
        )
    return mass


def local_space(kind, tau):
    vecs = []
    for g in range(nf):
        firms = win[g]
        ix = dofs(firms)
        if len(ix) == 0:
            continue
        if kind == "map":
            Mw = M1[np.ix_(ix, ix)]
            lam, Qm = np.linalg.eigh((Mw + Mw.T) / 2)
            R = Qm * np.sqrt(np.maximum(lam, 0))
            th, Yv = np.linalg.eigh(R.T @ S[np.ix_(ix, ix)] @ R)
            V = R @ Yv
            sel = th < tau * tmax1
        else:  # element-only: window Neumann matrix vs its level-block-diagonal part
            pos = {j: i for i, j in enumerate(ix)}
            Nw = np.zeros((len(ix), len(ix)))
            inside = set(firms.tolist())
            seen = set()
            for h in firms:
                for k in workers_of_f[h]:
                    if k in seen or not set(firms_of_w[k].tolist()) <= inside:
                        continue
                    seen.add(k)
                    cols, Ek = elements[k]
                    keep = [i for i, j in enumerate(cols) if j in pos]
                    gi = [pos[cols[i]] for i in keep]
                    Nw[np.ix_(gi, gi)] += Ek[np.ix_(keep, keep)]
            Bw = np.zeros_like(Nw)
            for h in firms:
                li = [pos[j] for j in (h, nf + h) if j in pos]
                Bw[np.ix_(li, li)] = Nw[np.ix_(li, li)]
            Bw += 1e-14 * np.trace(Bw) / len(ix) * np.eye(len(ix))
            lb, Qb = np.linalg.eigh(Bw)
            Bi = Qb / np.sqrt(np.maximum(lb, 1e-300))
            th, Yv = np.linalg.eigh(Bi.T @ Nw @ Bi)
            V = Bi @ Yv
            sel = th < tau
        for k in np.flatnonzero(sel):
            v = np.zeros(n)
            v[ix] = V[:, k]
            mass = owned(firms, v)
            if firms[np.argmax(mass)] == g:
                vecs.append(v)
    return np.array(vecs).T if vecs else np.zeros((n, 0))


tmax1 = spectrum(M1).max()
Zy = np.zeros((n, ny))
for j in range(ny):
    if live[2 * nf + j]:
        Zy[2 * nf + j, j] = 1.0
for tau in TAUS:
    Mb, k = balanced(M1, np.c_[local_space("map", tau), Zy])
    report(f"V2 + map-aware local, τ={tau:.0e}", Mb, k)
for tau in TAUS:
    Mb, k = balanced(M1, np.c_[local_space("elem", tau), Zy])
    report(f"V3 + element-only local, τ={tau:.0e}", Mb, k)

# ---- V4: the brief's structural columns (prototype/scale2.py's structure pass), ns only ------------
if spec == "ns":
    TAU, NCUT = 1e-2, 1e-9
    src = open(
        "/Users/kristof/Projects/within/.compressed/structural-deflation/prototype/scale2.py"
    ).read()
    part = src[
        src.index("# ---- spells in the exactly shared limit") : src.index(
            "# ---- U = (I"
        )
    ]
    nk = 2 * (nf + ny)
    env = dict(
        np=np,
        sp=sp,
        connected_components=connected_components,
        os=os,
        time=time,
        T0=time.time(),
        TAU=TAU,
        NCUT=NCUT,
        w=w,
        f=f,
        wz=wz,
        fz=fz,
        N=N,
        nw=nw,
        nf=nf,
        fmean=fmean,
        fnorm=fnorm,
        nk=nk,
    )
    exec(compile(part, "scale2_structure", "exec"), env)
    Zp = env["Z"].tocoo()
    Zs = np.zeros((n, Zp.shape[1]))
    rowmap = np.where(Zp.row % 2 == 0, Zp.row // 2, nf + Zp.row // 2)
    Zs[rowmap, Zp.col] = Zp.data
    Zs[~live] = 0
    Mb, k = balanced(M1, np.c_[Zs, Zy])
    report(f"V4 + structural ({Zp.shape[1]} cols)", Mb, k)
