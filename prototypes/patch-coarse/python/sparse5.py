"""Sparse: one cover (Schwarz + level domains) and the local spectral coarse space from surrogate windows.

python sparse5.py <n_obs> <mobility> <spec ns|et>   env TAUS, RADIUS (2), MAXFIRMS (600), STRUCT (1: ns)
Reports coarse columns, window sizes, build time, PCG iterations on the normal equations to 1e-5..1e-8.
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
TAUS = [float(t) for t in os.environ.get("TAUS", "1e-3,1e-2").split(",")]
RADIUS = int(os.environ.get("RADIUS", "2"))
MAXFIRMS = int(os.environ.get("MAXFIRMS", "600"))
MAXIT = int(os.environ.get("MAXIT", "3000"))
T0 = time.time()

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
S = (Dk.T @ Dk - Gke @ sp.diags(dinv) @ Gke.T).tocsr()
S = ((S + S.T) / 2).tocsr()
d = S.diagonal()
live = d > 1e-12 * d.max()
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
print(
    f"=== n_obs {N} mobility {mobility} {spec}: firms {nf}, unknowns {n}, live {live.sum()}, nnz(S) {S.nnz}  ({time.time() - T0:.0f}s)",
    flush=True,
)

# ---- one cover: pair domains (count 3 per firm channel, 4 per year) plus a level domain each --------
c = np.r_[np.full(2 * nf, 3.0), np.full(ny, 4.0)]
sc, wl = np.sqrt(c / (c + 1)), 1 / np.sqrt(c + 1)
lb = np.zeros((nf, 2, 2))
for l in range(nf):
    cc = [j for j in (l, nf + l) if live[j]]
    if cc:
        blk = np.linalg.pinv(S[cc][:, cc].toarray(), rcond=1e-13, hermitian=True)
        for i, ji in enumerate(cc):
            for k, jk in enumerate(cc):
                lb[l, ji // nf, jk // nf] = blk[i, k]
yb = np.where(live[2 * nf :], 1 / np.where(live[2 * nf :], d[2 * nf :], 1), 0)


def level(x):
    out = np.zeros(n)
    xi, xs = x[:nf], x[nf : 2 * nf]
    out[:nf] = lb[:, 0, 0] * xi + lb[:, 0, 1] * xs
    out[nf : 2 * nf] = lb[:, 1, 0] * xi + lb[:, 1, 1] * xs
    out[2 * nf :] = yb * x[2 * nf :]
    return out


def M1(x):
    x = np.where(live, x, 0.0)
    out = sc * smap.apply(np.ascontiguousarray(sc * x), threads=4) + wl * level(wl * x)
    return np.where(live, out, 0.0)


def pcg(Mop):
    x, rr = np.zeros(n), b.copy()
    z = Mop(rr)
    p, rz, nb = z.copy(), rr @ z, np.linalg.norm(b)
    hits = {}
    for it in range(1, MAXIT + 1):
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
        z = Mop(rr)
        rz, old = rr @ z, rz
        p = z + (rz / old) * p
    return " / ".join(str(hits.get(t, f">{MAXIT}")) for t in (1e-5, 1e-6, 1e-7, 1e-8))


def balanced(Mop, Z):
    """Q + (I − QS) M (I − SQ), Q = Z (ZᵀSZ)⁺ Zᵀ; Z sparse, columns orthonormalized per block upstream."""
    Z = sp.csc_matrix(Z)
    SZ = (S @ Z).tocsc()
    S0 = (Z.T @ SZ).toarray()
    ev, evec = np.linalg.eigh((S0 + S0.T) / 2)
    ok = ev > 1e-12 * ev.max()
    S0i = (evec[:, ok] / ev[ok]) @ evec[:, ok].T

    def Mb(rv):
        qr = Z @ (S0i @ (Z.T @ rv))
        t = Mop(rv - SZ @ (S0i @ (Z.T @ rv)))
        return qr + t - Z @ (S0i @ (SZ.T @ t))

    return Mb, Z.shape[1]


def report(name, Mop, k=0, extra=""):
    t = time.time()
    its = pcg(Mop)
    print(
        f"    {name:<44} coarse {k:5d}  PCG 1e-5/6/7/8: {its}  (solve {time.time() - t:.0f}s){extra}",
        flush=True,
    )


report("V1 Schwarz + level domains (PoU)", M1)

# ---- firm graph, hop balls ------------------------------------------------------------------------
wstart = np.searchsorted(w, np.arange(nw + 1))
firms_of_w = [np.unique(f[wstart[k] : wstart[k + 1]]) for k in range(nw)]
nbr = [set() for _ in range(nf)]
for fs in firms_of_w:
    for g in fs:
        nbr[g].update(fs.tolist())
for g in range(nf):
    nbr[g].discard(g)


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


# ---- within's pair operators on the firm channels (years never enter a window) --------------------
G = (Dk.T @ Dk).tocsr()
gdiag = G.diagonal()
fpairs = []  # (channel offset, sparse nf×nf operator on that channel's firms)
for off in (0, nf):
    fpairs.append(
        (off, sp.diags(gdiag[off : off + nf]).tocsr())
    )  # (channel, Y) pair cut to the firms
    for cc in (2 * np.arange(nw), 2 * np.arange(nw) + 1):
        Gqc = (Dk[:, off : off + nf].T @ De[:, cc]).tocsr()
        gcc = np.asarray(De[:, cc].multiply(De[:, cc]).sum(axis=0)).ravel()
        gi = np.where(gcc > 1e-12, 1 / np.where(gcc > 0, gcc, 1), 0)
        fpairs.append(
            (
                off,
                (sp.diags(gdiag[off : off + nf]) - Gqc @ sp.diags(gi) @ Gqc.T).tocsr(),
            )
        )
W3 = 1 / np.sqrt(3.0)
_v = np.where(live, np.random.default_rng(3).standard_normal(n), 0.0)
for _ in range(40):  # θmax of the one-cover map by power iteration; τ is relative to it
    _u = M1(S @ _v)
    tmax = np.linalg.norm(_u) / np.linalg.norm(_v)
    _v = _u / np.linalg.norm(_u)
print(f"    θmax(M1 S) ≈ {tmax:.3f}", flush=True)


def surrogate(firms, ix):
    """The one-cover map on a window from local data only: each pair operator cut to the window
    (Dirichlet), pseudo-inverted, PoU-weighted; plus the level blocks."""
    m = len(ix)
    pos = {j: i for i, j in enumerate(ix)}
    Mw = np.zeros((m, m))
    for off, A in fpairs:
        g = np.array([off + h for h in firms if (off + h) in pos])
        if len(g) == 0:
            continue
        Ad = A[g - off][:, g - off].toarray()
        Ai = np.linalg.pinv((Ad + Ad.T) / 2, rcond=1e-12, hermitian=True)
        li = [pos[j] for j in g]
        Mw[np.ix_(li, li)] += (W3 * W3) * Ai
    Mw *= 3.0 / 4.0  # sc² on firm channels
    for h in firms:
        li = [(pos[j], j // nf) for j in (h, nf + h) if j in pos]
        for i, ci in li:
            for k, ck in li:
                Mw[i, k] += 0.25 * lb[h, ci, ck]
    return Mw


def local_space(tau):
    by_owner, sizes = {}, []
    for g in range(nf):
        dist = ball(g, RADIUS)
        firms = np.array(sorted(dist))
        idx = np.r_[firms, nf + firms]
        ix = idx[live[idx]]
        sizes.append(len(firms))
        if len(ix) == 0:
            continue
        Mw = surrogate(firms, ix)
        lam, Qm = np.linalg.eigh((Mw + Mw.T) / 2)
        R = Qm * np.sqrt(np.maximum(lam, 0))
        Sw = S[ix][:, ix].toarray()
        th, Yv = np.linalg.eigh(R.T @ Sw @ R)
        V = R @ Yv
        for k in np.flatnonzero((th < tau * tmax) & (th > 1e-10 * tmax)):
            v = V[:, k] / np.linalg.norm(V[:, k])
            mass = np.zeros(nf)
            np.add.at(
                mass, ix % nf, v * v
            )  # firm of each dof (years excluded from windows)
            by_owner.setdefault(int(np.argmax(mass)), []).append((ix, v))
    cols = []
    for vs in by_owner.values():
        sup = np.unique(np.concatenate([ix for ix, _ in vs]))
        pos = {j: i for i, j in enumerate(sup)}
        Vm = np.zeros((len(sup), len(vs)))
        for k, (ix, v) in enumerate(vs):
            Vm[[pos[j] for j in ix], k] = v
        U, s_, _ = np.linalg.svd(Vm, full_matrices=False)
        for k in np.flatnonzero(s_ > 0.1 * s_[0]):
            cols.append((sup, U[:, k]))
    rows = np.concatenate([s for s, _ in cols]) if cols else np.zeros(0, int)
    vals = np.concatenate([u for _, u in cols]) if cols else np.zeros(0)
    colid = (
        np.concatenate([np.full(len(s), k) for k, (s, _) in enumerate(cols)])
        if cols
        else np.zeros(0, int)
    )
    Z = sp.csc_matrix((vals, (rows, colid)), shape=(n, len(cols)))
    return Z, int(np.max(sizes)), float(np.mean(sizes))


Zy = sp.csc_matrix(
    (np.ones(ny), (2 * nf + np.arange(ny), np.arange(ny))), shape=(n, ny)
)
for tau in TAUS:
    t = time.time()
    Zl, smax, smean = local_space(tau)
    tb = time.time() - t
    Mb, k = balanced(M1, sp.hstack([Zl, Zy]))
    report(
        f"local 2-hop τ={tau:.0e}",
        Mb,
        k,
        f"  build {tb:.0f}s, window firms mean {smean:.0f} max {smax}, Z nnz {Zl.nnz}",
    )

if spec == "ns" and os.environ.get("STRUCT", "1") == "1":
    t = time.time()
    TAU, NCUT = 1e-2, 1e-9
    src = open(
        "/Users/kristof/Projects/within/.compressed/structural-deflation/prototype/scale2.py"
    ).read()
    part = src[
        src.index("# ---- spells in the exactly shared limit") : src.index(
            "# ---- U = (I"
        )
    ]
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
        nk=2 * (nf + ny),
    )
    exec(compile(part, "scale2_structure", "exec"), env)
    Zp = env["Z"].tocoo()
    rowmap = np.where(Zp.row % 2 == 0, Zp.row // 2, nf + Zp.row // 2)
    Zs = sp.csc_matrix(
        (Zp.data * live[rowmap], (rowmap, Zp.col)), shape=(n, Zp.shape[1])
    )
    tb = time.time() - t
    Mb, k = balanced(M1, sp.hstack([Zs, Zy]))
    report(f"structural (brief, {Zp.shape[1]} cols)", Mb, k, f"  build {tb:.0f}s")
