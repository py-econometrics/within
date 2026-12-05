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
_t = time.time()
smap = Solver(
    effects, preconditioner=PreconditionerConfig.Additive(), threads=4
).preconditioner
t_schwarz = time.time() - _t
print(
    f"=== n_obs {N} mobility {mobility} {spec}: firms {nf}, unknowns {n}, live {live.sum()}, nnz(S) {S.nnz}; Schwarz Solver build {t_schwarz:.3f}s  ({time.time() - T0:.0f}s)",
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
    if (
        os.environ.get("UNITDIAG", "1") == "1"
    ):  # unit diagonal first, so the cut is relative per column
        dg = np.sqrt(np.maximum(np.diag(S0), 1e-300))
        S0s = S0 / dg[:, None] / dg[None, :]
        ev, evec = np.linalg.eigh((S0s + S0s.T) / 2)
        ok = ev > 1e-10 * ev.max()
        S0i = ((evec[:, ok] / ev[ok]) @ evec[:, ok].T) / dg[:, None] / dg[None, :]
    else:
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


# ---- strong firm graph: s_fg = max over channel pairs |S_ij| / √(S_ii S_jj) ------------------------
THETA = [float(t) for t in os.environ.get("THETA", "0.1,0.25").split(",")]
CAP = int(os.environ.get("CAP", "64"))
t = time.time()
Sc = S.tocoo()
m = (Sc.row < 2 * nf) & (Sc.col < 2 * nf) & live[Sc.row] & live[Sc.col]
fi, fj = Sc.row[m] % nf, Sc.col[m] % nf
off = fi != fj
st = np.abs(Sc.data[m][off]) / np.sqrt(d[Sc.row[m][off]] * d[Sc.col[m][off]])
Fs = sp.coo_matrix((st, (fi[off], fj[off])), shape=(nf, nf)).tocsr()
Fs = Fs.maximum(
    Fs.T
).tocsr()  # duplicates summed by coo→csr; take max via a second pass below
Fs.sum_duplicates()
t_strength = time.time() - t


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


def strong_windows(theta):
    """Windows = strong components (edges with s_fg > θ), chunked by BFS at CAP firms, each with its
    ring of strong neighbours; singletons skipped (a lone firm is the level block's)."""
    E = Fs.copy()
    E.data = (E.data > theta).astype(float)
    E.eliminate_zeros()
    ncomp, comp = connected_components(E, directed=False)
    sizes = np.bincount(comp)
    windows = []
    indptr, indices = E.indptr, E.indices
    assigned = np.zeros(nf, bool)
    for g in np.argsort(comp, kind="stable"):
        if assigned[g] or sizes[comp[g]] < 2:
            continue
        core, frontier = [g], [g]
        assigned[g] = True
        while frontier and len(core) < CAP:
            nxt = []
            for x in frontier:
                for z in indices[indptr[x] : indptr[x + 1]]:
                    if not assigned[z] and len(core) < CAP:
                        assigned[z] = True
                        core.append(z)
                        nxt.append(z)
            frontier = nxt
        if os.environ.get("RING", "strong") == "all":
            cand = {}
            for x in core:
                lo, hi = Fs.indptr[x], Fs.indptr[x + 1]
                for z, sv in zip(Fs.indices[lo:hi], Fs.data[lo:hi]):
                    if z not in cand or sv > cand[z]:
                        cand[z] = sv
            for x in core:
                cand.pop(x, None)
            ring = set(
                sorted(cand, key=cand.get, reverse=True)[
                    : int(os.environ.get("RINGCAP", "64"))
                ]
            )
        else:
            ring = {z for x in core for z in indices[indptr[x] : indptr[x + 1]]} - set(
                core
            )
        windows.append((np.array(core), np.array(sorted(set(core) | ring))))
    return windows


def local_space(tau, theta):
    t = time.time()
    windows = strong_windows(theta)
    t_win = time.time() - t
    cols, sizes = [], []
    for core, firms in windows:
        idx = np.r_[firms, nf + firms]
        ix = idx[live[idx]]
        sizes.append(len(firms))
        if len(ix) == 0:
            continue
        Mw = surrogate(firms, ix)
        lam, Qm = np.linalg.eigh((Mw + Mw.T) / 2)
        R = Qm * np.sqrt(np.maximum(lam, 0))
        th, Yv = np.linalg.eigh(R.T @ S[ix][:, ix].toarray() @ R)
        V = R @ Yv
        coreset = set(core.tolist())
        for k in np.flatnonzero((th < tau * tmax) & (th > 1e-10 * tmax)):
            v = V[:, k] / np.linalg.norm(V[:, k])
            mass = np.zeros(nf)
            np.add.at(mass, ix % nf, v * v)
            if (
                os.environ.get("OWN", "1") == "0" or int(np.argmax(mass)) in coreset
            ):  # the window whose core holds its heaviest firm owns it
                cols.append((ix, v))
    rows = np.concatenate([s for s, _ in cols]) if cols else np.zeros(0, int)
    vals = np.concatenate([u for _, u in cols]) if cols else np.zeros(0)
    colid = (
        np.concatenate([np.full(len(s), k) for k, (s, _) in enumerate(cols)])
        if cols
        else np.zeros(0, int)
    )
    Z = sp.csc_matrix((vals, (rows, colid)), shape=(n, len(cols)))
    sz = np.array(sizes) if sizes else np.zeros(1)
    return Z, len(windows), int(sz.max()), float(sz.mean()), t_win


Zy = sp.csc_matrix(
    (np.ones(ny), (2 * nf + np.arange(ny), np.arange(ny))), shape=(n, ny)
)
if os.environ.get("GAUGE", "1") == "1":
    # Per connected component larger than any window: its caller-coordinate slope gauge (b = 1 on every
    # firm: x_int = fmean, x_slope = fnorm), the component-wide mode no window can hold.
    Fa = Fs.copy()
    Fa.data[:] = 1.0
    ncc, cc = connected_components(Fa, directed=False)
    big = np.flatnonzero(np.bincount(cc) > CAP)
    rows_g, vals_g, cols_g = [], [], []
    for k, comp_id in enumerate(big):
        fs = np.flatnonzero(cc == comp_id)
        for j, v in ((fs, fmean[fs]), (nf + fs, fnorm[fs])):
            rows_g.append(j)
            vals_g.append(v * live[j])
            cols_g.append(np.full(len(j), k))
    Zg = (
        sp.csc_matrix(
            (np.concatenate(vals_g), (np.concatenate(rows_g), np.concatenate(cols_g))),
            shape=(n, len(big)),
        )
        if len(big)
        else sp.csc_matrix((n, 0))
    )
    print(
        f"    component slope gauges: {len(big)} (components {ncc}, largest {np.bincount(cc).max()} firms)",
        flush=True,
    )
    Zy = sp.hstack([Zy, Zg]).tocsc()
print(
    f"    strength graph {t_strength:.2f}s; firms with an edge above θ: "
    + ", ".join(
        f"{th}: {int(np.sum(np.asarray((Fs > th).sum(axis=1)).ravel() > 0))}"
        for th in THETA
    ),
    flush=True,
)

theta, tau = THETA[0], TAUS[-1]
Zl, nwin, smax, smean, _ = local_space(tau, theta)
Zall = sp.hstack([Zl, Zy]).tocsc()
Mb, k = balanced(M1, Zall)
print(f"    coarse {k} (local {Zl.shape[1]}), θ={theta} τ={tau:.0e}", flush=True)

# ---- Lanczos on K = M_bal S, self-adjoint in the S inner product; full reorthogonalization ---------
KL = int(os.environ.get("KL", "400"))
rng2 = np.random.default_rng(5)
v = Mb(S @ np.where(live, rng2.standard_normal(n), 0.0))
Sv = S @ v
nv = np.sqrt(v @ Sv)
V, SV = [v / nv], [Sv / nv]
alpha, beta = [], []
for j in range(KL):
    wv = Mb(SV[-1])
    a_ = wv @ SV[-1]
    alpha.append(a_)
    wv = wv - a_ * V[-1] - (beta[-1] * V[-2] if beta else 0)
    Vm, SVm = np.array(V), np.array(SV)
    for _ in range(2):  # full reorthogonalization in ⟨·,·⟩_S
        wv -= Vm.T @ (SVm @ wv)
    Sw = S @ wv
    b_ = np.sqrt(max(wv @ Sw, 0))
    if b_ < 1e-12:
        break
    beta.append(b_)
    V.append(wv / b_)
    SV.append(Sw / b_)
m_ = len(alpha)
T = np.diag(alpha) + np.diag(beta[: m_ - 1], 1) + np.diag(beta[: m_ - 1], -1)
th, Yt = np.linalg.eigh(T)
Vm = np.array(V[:m_]).T
tmax_k = th.max()
resid = np.abs(beta[m_ - 1] * Yt[-1, :]) if len(beta) >= m_ else np.zeros(m_)
print(
    f"    Lanczos {m_} steps: θmax {tmax_k:.3f}; smallest θ/θmax: "
    + " ".join(f"{t / tmax_k:.1e}" for t in th[:12]),
    flush=True,
)

# ---- classify the slowest Ritz vectors -------------------------------------------------------------
Fa = Fs.copy()
Fa.data[:] = 1.0
ncc, cc = connected_components(Fa, directed=False)
E = Fs.copy()
E.data = (E.data > theta).astype(float)
E.eliminate_zeros()
nsc, scomp = connected_components(E, directed=False)
ssize, csize = np.bincount(scomp), np.bincount(cc)
covered = np.zeros(nf, bool)
for core, firms in strong_windows(theta):
    covered[core] = True
brk = np.r_[True, (w[1:] != w[:-1]) | (f[1:] != f[:-1])]
sid = np.cumsum(brk) - 1
ns_ = sid[-1] + 1
slen = np.bincount(sid)
sw_ = w[brk]
nfw = np.zeros(nw, int)
np.add.at(nfw, sw_, 1)
s_mover = nfw[sw_] > 1
print(
    f"    {'k':>2} {'θ/θmax':>8} {'res':>7} {'firms90':>7} {'comp size':>9} {'strong comps':>12} {'in windows':>10} "
    f"{'spells90':>8} {'len1':>5} {'len≤2':>5} {'mover':>5} {'gauge-like':>10}"
)
gauge = np.zeros(n)
gauge[:nf] = fmean
gauge[nf : 2 * nf] = fnorm
for kk in range(min(10, m_)):
    x = Vm @ Yt[:, kk]
    mass = x[:nf] ** 2 + x[nf : 2 * nf] ** 2
    order = np.argsort(mass)[::-1]
    cm = np.cumsum(mass[order]) / mass.sum()
    top = order[: int(np.searchsorted(cm, 0.9) + 1)]
    comps = np.unique(cc[top])
    scs = np.unique(scomp[top])
    res_ = proj(Dk @ x)
    e_s = np.bincount(sid, res_ * res_, ns_)
    so = np.argsort(e_s)[::-1]
    ce = np.cumsum(e_s[so]) / e_s.sum()
    t90 = so[: int(np.searchsorted(ce, 0.9) + 1)]
    wgt = e_s[t90] / e_s[t90].sum()
    # how much of x is a (component-restricted) caller slope gauge: cos with the gauge on its support
    gs = np.where(
        np.isin(np.r_[np.arange(nf), np.arange(nf), np.full(ny, -1)], top), gauge, 0
    )
    cosg = abs(x @ gs) / (np.linalg.norm(x) * max(np.linalg.norm(gs), 1e-300))
    print(
        f"    {kk:>2} {th[kk] / tmax_k:8.1e} {resid[kk] / tmax_k:7.1e} {len(top):7d} {csize[comps].max():9d} "
        f"{len(scs):5d} (max {ssize[scs].max():3d}) {covered[top].mean():10.2f} {len(t90):8d} "
        f"{np.sum(wgt * (slen[t90] == 1)):5.2f} {np.sum(wgt * (slen[t90] <= 2)):5.2f} {np.sum(wgt * s_mover[t90]):5.2f} {cosg:10.2f}"
    )


Zd = Zall.tocsc()
SZd = (S @ Zd).tocsc()
S0 = (Zd.T @ SZd).toarray()
print(
    f"    coarse columns {Zd.shape[1]}; S0 diag min/max {np.diag(S0).min():.1e}/{np.diag(S0).max():.1e}"
)
for kk in range(4):
    x = Vm @ Yt[:, kk]
    mass = x[:nf] ** 2 + x[nf : 2 * nf] ** 2
    hf = np.argsort(mass)[::-1][:3]
    # columns touching the heaviest firm
    rowsel = np.r_[hf, nf + hf]
    touch = np.unique(Zd[rowsel].nonzero()[1])
    xs = x / np.linalg.norm(x)
    cosines = [
        abs(xs @ Zd[:, j].toarray().ravel()) / np.linalg.norm(Zd[:, j].toarray())
        for j in touch
    ]
    # least-squares fit of x by the touching columns
    if len(touch):
        Zt = Zd[:, touch].toarray()
        coef, *_ = np.linalg.lstsq(Zt, xs, rcond=None)
        fit = np.linalg.norm(xs - Zt @ coef)
    else:
        fit = 1.0
    ex = x @ (S @ x)
    print(
        f"      k{kk}: θ/θmax {th[kk] / tmax_k:.1e}, ‖x‖₂ {np.linalg.norm(x):.1e} (xᵀSx {ex:.1e}); heaviest {hf.tolist()} "
        f"mass share {mass[hf].sum() / mass.sum():.2f}; columns touching {len(touch)}, max |cos| "
        f"{max(cosines) if cosines else 0:.3f}, LS residual by them {fit:.2e}; "
        f"dofs live {[bool(live[j]) for j in rowsel]}"
    )
    # the window around hf[0] and its local slow vectors, and their cos with x
    for core, firms in strong_windows(theta):
        if hf[0] not in core:
            continue
        idx = np.r_[firms, nf + firms]
        ix = idx[live[idx]]
        Mw = surrogate(firms, ix)
        lam, Qm = np.linalg.eigh((Mw + Mw.T) / 2)
        R = Qm * np.sqrt(np.maximum(lam, 0))
        thw, Yw = np.linalg.eigh(R.T @ S[ix][:, ix].toarray() @ R)
        Vw = R @ Yw
        for q in range(min(4, len(thw))):
            vq = np.zeros(n)
            vq[ix] = Vw[:, q] / np.linalg.norm(Vw[:, q])
            print(
                f"         window core {core.tolist()[:6]} firms {len(firms)}: local θ/θmax {thw[q] / tmax:.1e}, |cos(x, v)| {abs(xs @ vq):.3f}"
            )
