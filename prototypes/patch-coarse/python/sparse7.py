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
rng = np.random.default_rng(int(os.environ.get("SEED", "7")))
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
    wz, fz = (
        year,
        year
        + EPS
        * np.random.default_rng(int(os.environ.get("SEED", "7")) + 4).standard_normal(
            len(year)
        ),
    )
else:
    wz, fz = cohort[wid] + year, tenure.ravel()
YBENCH = None
if (
    os.environ.get("BENCH", "0") == "1"
):  # the #619 akm_slopes panels exactly (seed 42, their response)
    from benchmarks.suites.akm_slopes import _SPECS, _mover_panel, _slope_case

    _panel = _mover_panel(n_obs, AssortativeMobility(mobility=mobility), 42)
    _case = _slope_case(
        _panel,
        dict(_SPECS)["near_shared_year" if spec == "ns" else "experience_tenure"],
        42,
    )
    w, f, y = (c.astype(np.int64) for c in _panel.codes)
    wz = np.asarray(
        _case.effects[0].slopes[0]
        if hasattr(_case.effects[0], "slopes")
        else (_panel.year if spec == "ns" else _panel.experience),
        dtype=np.float64,
    )
    if spec == "ns":
        _rng = np.random.default_rng(42)
        from benchmarks.suites.akm_slopes import _make_response

        _make_response(_panel.codes, _panel.n_levels, _rng)
        wz, fz = (
            _panel.year,
            _panel.year + 1e-3 * _rng.standard_normal(len(_panel.year)),
        )
    else:
        wz, fz = _panel.experience, _panel.tenure
    YBENCH = np.asarray(_case.y, dtype=np.float64)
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
if YBENCH is not None:
    yv = YBENCH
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
_sll = np.zeros((nf, 2, 2))
_sll[:, 0, 0], _sll[:, 1, 1] = d[:nf], d[nf : 2 * nf]
_sll[:, 0, 1] = _sll[:, 1, 0] = S.diagonal(nf)[:nf]
_lm = np.c_[live[:nf], live[nf : 2 * nf]].astype(float)
_sll *= _lm[:, :, None] * _lm[:, None, :]
_ev, _evec = np.linalg.eigh(_sll)
_ok = _ev > 1e-13 * np.maximum(_ev[:, -1:], 1e-300)
_inv = np.where(_ok, 1 / np.where(_ok, _ev, 1), 0)
lb = np.einsum("lik,lk,ljk->lij", _evec, _inv, _evec)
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


DATASPACE = os.environ.get("DATASPACE", "1") == "1"


def Sop(x):
    return Dk.T @ proj(Dk @ x) if DATASPACE else S @ x


def proj_cols(X):
    return X - De @ (sp.diags(dinv) @ (De.T @ X))


def pcg(Mop):
    x, rr = np.zeros(n), b.copy()
    z = Mop(rr)
    p, rz, nb = z.copy(), rr @ z, np.linalg.norm(b)
    hits = {}
    best = (1.0, 0)
    for it in range(1, MAXIT + 1):
        q = Sop(p)
        al = rz / (p @ q)
        x += al * p
        rr -= al * q
        rel = np.linalg.norm(rr) / nb
        if rel < best[0]:
            best = (rel, it)
        for t in (1e-5, 1e-6, 1e-7, 1e-8):
            if rel <= t and t not in hits:
                hits[t] = it
        if rel <= 1e-8:
            break
        z = Mop(rr)
        rz, old = rr @ z, rz
        p = z + (rz / old) * p
    tru = np.linalg.norm(b - Sop(x)) / nb
    return (
        " / ".join(str(hits.get(t, f">{MAXIT}")) for t in (1e-5, 1e-6, 1e-7, 1e-8))
        + f"  [min rel {best[0]:.1e} at {best[1]}, true final {tru:.1e}]"
    )


def lsmr(Mop):
    """Preconditioned LSMR on A_r = proj∘Dk: Golub–Kahan in the M⁻¹ inner product (no factor of M).
    Stops on the true ‖A_rᵀ(b − A_r x)‖/‖A_rᵀ b‖, the same quantity PCG reports."""
    A = lambda v: proj(Dk @ v)
    At = lambda u: np.where(live, Dk.T @ proj(u), 0.0)
    u = proj(yv)
    beta = np.linalg.norm(u)
    u = u / beta
    pv = At(u)
    vt = Mop(pv)
    alpha = np.sqrt(pv @ vt)
    v = vt / alpha
    q = pv / alpha
    zetabar, alphabar, rho, rhobar, cbar, sbar = alpha * beta, alpha, 1.0, 1.0, 1.0, 0.0
    h, hbar, x = v.copy(), np.zeros(n), np.zeros(n)
    nb = np.linalg.norm(b)
    hits, best = {}, (1.0, 0)
    for it in range(1, MAXIT + 1):
        u = A(v) - alpha * u
        beta = np.linalg.norm(u)
        u = u / beta
        pv = At(u) - beta * q
        vt = Mop(pv)
        alpha = np.sqrt(max(pv @ vt, 0.0))
        if alpha == 0:
            break
        v = vt / alpha
        q = pv / alpha
        rhoold = rho
        rho = np.hypot(alphabar, beta)
        c_, s_ = alphabar / rho, beta / rho
        thetanew = s_ * alpha
        alphabar = c_ * alpha
        rhobarold = rhobar
        thetabar = sbar * rho
        rhotemp = cbar * rho
        rhobar = np.hypot(rhotemp, thetanew)
        cbar, sbar = rhotemp / rhobar, thetanew / rhobar
        zeta = cbar * zetabar
        zetabar = -sbar * zetabar
        hbar = h - (thetabar * rho / (rhoold * rhobarold)) * hbar
        x = x + (zeta / (rho * rhobar)) * hbar
        h = v - (thetanew / rho) * h
        rel = np.linalg.norm(At(proj(yv) - A(x))) / nb
        if rel < best[0]:
            best = (rel, it)
        for t in (1e-5, 1e-6, 1e-7, 1e-8):
            if rel <= t and t not in hits:
                hits[t] = it
        if rel <= 1e-8:
            break
    return (
        " / ".join(str(hits.get(t, f">{MAXIT}")) for t in (1e-5, 1e-6, 1e-7, 1e-8))
        + f"  [min rel {best[0]:.1e} at {best[1]}]"
    )


def balanced(Mop, Z):
    """Q + (I − QS) M (I − SQ), Q = Z (ZᵀSZ)⁺ Zᵀ; Z sparse, columns orthonormalized per block upstream."""
    Z = sp.csc_matrix(Z)
    if os.environ.get("BLOCK", "0") == "1":
        return balanced_block(Mop, Z)
    SZ = (
        sp.csc_matrix(Dk.T @ proj_cols((Dk @ Z).toarray()))
        if DATASPACE
        else (S @ Z).tocsc()
    )
    S0 = (Z.T @ SZ).toarray()
    if os.environ.get("PIVCHOL", "1") == "1":
        # Rank-revealing basis: unit diagonal, then pivoted Cholesky; a column whose S-residual against
        # the kept ones is below PTOL of its own S-norm is dropped (a duplicate), the rest inverted exactly.
        dg = np.sqrt(np.maximum(np.diag(S0), 1e-300))
        A_ = S0 / dg[:, None] / dg[None, :]
        k_ = A_.shape[0]
        resid = np.diag(A_).copy()
        Lc = np.zeros((k_, k_))
        keep_ = []
        ptol = float(os.environ.get("PTOL", "1e-6"))
        for j in range(k_):
            p_ = int(np.argmax(np.where(np.isin(np.arange(k_), keep_), -1.0, resid)))
            if resid[p_] <= ptol:
                break
            col = (A_[:, p_] - Lc[:, : len(keep_)] @ Lc[p_, : len(keep_)]) / np.sqrt(
                resid[p_]
            )
            Lc[:, len(keep_)] = col
            resid = resid - col * col
            keep_.append(p_)
        keep_ = np.array(sorted(keep_))
        Zk = Z[:, keep_]
        SZk = SZ[:, keep_]
        S0k = S0[np.ix_(keep_, keep_)]
        S0i_k = np.linalg.inv((S0k + S0k.T) / 2)

        def Mb(rv):
            qr = Zk @ (S0i_k @ (Zk.T @ rv))
            t = Mop(rv - SZk @ (S0i_k @ (Zk.T @ rv)))
            return qr + t - Zk @ (S0i_k @ (SZk.T @ t))

        return Mb, len(keep_)
    if (
        os.environ.get("UNITDIAG", "0") == "1"
    ):  # unit diagonal first, so the cut is relative per column
        dg = np.sqrt(np.maximum(np.diag(S0), 1e-300))
        S0s = S0 / dg[:, None] / dg[None, :]
        ev, evec = np.linalg.eigh((S0s + S0s.T) / 2)
        ok = ev > float(os.environ.get("CUT", "1e-8")) * ev.max()
        S0i = ((evec[:, ok] / ev[ok]) @ evec[:, ok].T) / dg[:, None] / dg[None, :]
    else:
        ev, evec = np.linalg.eigh((S0 + S0.T) / 2)
        cut = float(os.environ.get("S0CUT", "1e-12"))
        ok = ev > cut * ev.max()
        print(
            f"      S0 {len(ev)}: λmax {ev.max():.1e}, dropped {int((~ok).sum())} (|λ|/λmax<{cut:.0e}); "
            f"λ/λmax in [1e-18,1e-12): {int(np.sum((ev >= 1e-18 * ev.max()) & (ev < 1e-12 * ev.max())))}, [1e-12,1e-9): {int(np.sum((ev >= 1e-12 * ev.max()) & (ev < 1e-9 * ev.max())))}",
            flush=True,
        )
        S0i = (evec[:, ok] / ev[ok]) @ evec[:, ok].T

    def Mb(rv):
        qr = Z @ (S0i @ (Z.T @ rv))
        t = Mop(rv - SZ @ (S0i @ (Z.T @ rv)))
        return qr + t - Z @ (S0i @ (SZ.T @ t))

    return Mb, Z.shape[1]


def balanced_block(Mop, Z):
    """Same map; S0 = ZᵀSZ sparse, unit-diagonal scaled, solved by block elimination: border = columns of
    degree > BORDER in S0's graph; the rest splits into independent blocks; each block and the border's
    Schur complement pseudo-inverted with the scaled cut CUT."""
    t = time.time()
    # exact nulls of S among the columns (rounding-level energy relative to their diagonal) never reach LSMR
    ezd = np.asarray(Z.multiply(Z).T @ d).ravel()
    ezs = np.asarray((Z.multiply(S @ Z)).sum(axis=0)).ravel()
    keepc = ezs > float(os.environ.get("ZNULL", "1e-13")) * ezd
    print(
        f"      null columns dropped: {int((~keepc).sum())} (largest relative energies dropped: {np.sort(ezs[~keepc] / np.maximum(ezd[~keepc], 1e-300))[-3:]})",
        flush=True,
    )
    Z = Z[:, np.flatnonzero(keepc)].tocsc()
    DZ = (Dk @ Z).tocsc()
    SZ = (Dk.T @ (DZ - De @ (sp.diags(dinv) @ (De.T @ DZ)))).tocsc()
    S0 = (Z.T @ SZ).tocsr()
    S0 = ((S0 + S0.T) / 2).tocsr()
    dg = np.sqrt(np.maximum(S0.diagonal(), 1e-300))
    Di = sp.diags(1 / dg)
    A = (Di @ S0 @ Di).tocsr()
    k = A.shape[0]
    cut = float(os.environ.get("CUT", "1e-11"))
    if os.environ.get("COARSE", "block") == "lu":
        import scipy.sparse.linalg as spl

        tl = time.time()
        lu = spl.splu(
            A.tocsc(),
            permc_spec=os.environ.get("PERM", "MMD_AT_PLUS_A"),
            diag_pivot_thresh=0.0,
            options=dict(SymmetricMode=True),
        )
        piv = np.abs(lu.U.diagonal())
        print(
            f"      coarse LU: {k} columns, nnz(S0) {A.nnz} ({A.nnz / k:.0f}/col), nnz(L+U) {lu.L.nnz + lu.U.nnz} "
            f"({(lu.L.nnz + lu.U.nnz) / k:.0f}/col), min pivot {piv.min():.1e}, factor {time.time() - tl:.2f}s, total {time.time() - t:.2f}s",
            flush=True,
        )

        def S0solve(r_):
            return lu.solve(r_ / dg) / dg

        def Mb(rv):
            qr = Z @ S0solve(Z.T @ rv)
            t_ = Mop(rv - SZ @ S0solve(Z.T @ rv))
            return qr + t_ - Z @ S0solve(SZ.T @ t_)

        return Mb, k
    deg = np.diff(A.indptr)
    border = np.flatnonzero(deg > int(os.environ.get("BORDER", "32")))
    rest = np.setdiff1d(np.arange(k), border)
    Arr = A[rest][:, rest]
    if len(rest) == 0:
        Arr = sp.csr_matrix((0, 0))
    nb_, lab = (
        connected_components(Arr, directed=False)
        if len(rest)
        else (0, np.zeros(0, int))
    )
    order = np.argsort(lab, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(lab))]
    rows_, cols_, vals_ = [], [], []
    dropped = 0
    for q in range(nb_):
        ix = order[bounds[q] : bounds[q + 1]]
        Bq = Arr[ix][:, ix].toarray()
        ev, U = np.linalg.eigh(Bq)
        ok = ev > cut
        dropped += int((~ok).sum())
        Bi = (U[:, ok] / ev[ok]) @ U[:, ok].T
        rows_.append(np.repeat(ix, len(ix)))
        cols_.append(np.tile(ix, len(ix)))
        vals_.append(Bi.ravel())
    Binv = (
        sp.csr_matrix(
            (np.concatenate(vals_), (np.concatenate(rows_), np.concatenate(cols_))),
            shape=(len(rest), len(rest)),
        )
        if nb_
        else sp.csr_matrix((0, 0))
    )
    Arb = A[rest][:, border].toarray()
    W_ = Binv @ Arb
    Sb = A[border][:, border].toarray() - Arb.T @ W_
    sd = np.sqrt(np.maximum(np.diag(Sb), 1e-300))
    ev, U = np.linalg.eigh(Sb / sd[:, None] / sd[None, :])
    ok = ev > cut
    dropped += int((~ok).sum())
    Sbi = ((U[:, ok] / ev[ok]) @ U[:, ok].T) / sd[:, None] / sd[None, :]
    sizes = np.bincount(lab) if nb_ else np.zeros(1, int)
    print(
        f"      coarse solve: {k} columns, border {len(border)}, blocks {nb_} (max {sizes.max()}), dropped {dropped}, build {time.time() - t:.2f}s",
        flush=True,
    )

    def S0solve(r_):
        r_ = r_ / dg
        rr, rb = r_[rest], r_[border]
        y_ = Binv @ rr
        xb = Sbi @ (rb - Arb.T @ y_)
        x_ = np.zeros(k)
        x_[rest] = y_ - W_ @ xb
        x_[border] = xb
        return x_ / dg

    def Mb(rv):
        qr = Z @ S0solve(Z.T @ rv)
        t_ = Mop(rv - SZ @ S0solve(Z.T @ rv))
        return qr + t_ - Z @ S0solve(SZ.T @ t_)

    return Mb, k


def report(name, Mop, k=0, extra=""):
    for solver in os.environ.get("SOLVER", "pcg").split(","):
        t = time.time()
        its = pcg(Mop) if solver == "pcg" else lsmr(Mop)
        print(
            f"    {name:<30} coarse {k:5d}  {solver.upper():4s} 1e-5/6/7/8: {its}  (solve {time.time() - t:.0f}s){extra}",
            flush=True,
        )


if os.environ.get("V1", "0") == "1":
    report("V1 Schwarz + level domains (PoU)", M1)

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


_Fa = Fs.copy()
_Fa.data[:] = 1.0
NCC, CC = connected_components(_Fa, directed=False)
CSIZE = np.bincount(CC)
CONDENSE = os.environ.get("CONDENSE", "0") == "1"
SMALL = CSIZE[CC] <= CAP  # firms in components no bigger than a window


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
        if assigned[g] or sizes[comp[g]] < 2 or (CONDENSE and SMALL[g]):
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
        ring = {z for x in core for z in indices[indptr[x] : indptr[x + 1]]} - set(core)
        windows.append((np.array(core), np.array(sorted(set(core) | ring))))
    return windows


RELG = None
EXTR = []
HARM = int(os.environ.get("HARM", "0"))
BUFCAP = int(os.environ.get("BUFCAP", "64"))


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
        Swd = S[ix][:, ix].toarray()
        dS = np.diag(Swd)
        Swr = Swd
        if (
            RELG is not None
        ):  # energy relative to the global columns: S − S Zg (ZgᵀSZg)⁺ ZgᵀS, cut to the window
            SZw = RELG[0][ix]
            Swr = Swd - SZw @ RELG[1] @ SZw.T
        ext = None
        if (
            HARM > 0
        ):  # oversampling: buffer firms relax to the minimum-energy extension (Dirichlet beyond)
            wset = set(firms.tolist())
            buf, front = {}, set(firms.tolist())
            for _ in range(HARM):
                nxt = set()
                for x in front:
                    lo, hi = Fs.indptr[x], Fs.indptr[x + 1]
                    for z, sv in zip(Fs.indices[lo:hi], Fs.data[lo:hi]):
                        if z not in wset and (z not in buf or sv > buf[z]):
                            buf[z] = sv
                            nxt.add(z)
                front = nxt
            bf = np.array(sorted(buf, key=buf.get, reverse=True)[:BUFCAP], int)
            if len(bf):
                bidx = np.r_[bf, nf + bf]
                bix = bidx[live[bidx]]
                Swb = S[ix][:, bix].toarray()
                Sbb = S[bix][:, bix].toarray()
                ev_, U_ = np.linalg.eigh((Sbb + Sbb.T) / 2)
                ok_ = ev_ > float(os.environ.get("BUFCUT", "1e-12")) * ev_.max()
                Ext = (
                    -((U_[:, ok_] / ev_[ok_]) @ U_[:, ok_].T) @ Swb.T
                )  # buffer response to window values
                Swr = Swr + Swb @ Ext  # Schur complement S_WW − S_WB S_BB⁺ S_BW
                ext = (bix, Ext)
        th, Yv = np.linalg.eigh(R.T @ ((Swr + Swr.T) / 2) @ R)
        V = R @ Yv
        coreset = set(core.tolist())
        for k in np.flatnonzero(th < tau * tmax):
            v = V[:, k] / np.linalg.norm(V[:, k])
            if os.environ.get("SNULL", "1") == "1":
                if (
                    v @ Swd @ v <= 1e-12 * (v * v) @ dS
                ):  # an exact null of S: LSMR never sees it
                    continue
            elif th[k] <= 1e-10 * tmax:
                continue
            mass = np.zeros(nf)
            np.add.at(mass, ix % nf, v * v)
            if (
                os.environ.get("OWN", "1") == "0" or int(np.argmax(mass)) in coreset
            ):  # the window whose core holds its heaviest firm owns it
                if ext is not None:
                    eb = ext[1] @ v
                    EXTR.append(np.linalg.norm(eb) / np.linalg.norm(v))
                    cols.append((np.r_[ix, ext[0]], np.r_[v, eb]))
                else:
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
    if os.environ.get("ALLCOMP", "1") == "1" and not CONDENSE:
        big, ratios = [], []
        for comp_id in range(ncc):
            fs = np.flatnonzero(cc == comp_id)
            gv = np.zeros(n)
            gv[fs], gv[nf + fs] = fmean[fs], fnorm[fs]
            gv *= live
            den = (gv * gv) @ d
            if den > 0:
                ratio = gv @ Sop(gv) / den  # data space: rounding ~u per row, not u/ε²
                ratios.append(ratio)
                if float(os.environ.get("GMIN", "1e-9")) < ratio < max(TAUS):
                    big.append(comp_id)
        big = np.array(big, int)
        rr_ = np.array(ratios)
        print(
            "    gauge energy ratios: "
            + "  ".join(
                f"<{t:.0e}: {int(np.sum(rr_ < t))}"
                for t in (1e-14, 1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1e-4, 1e-2)
            ),
            flush=True,
        )
    else:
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
if CONDENSE:
    # every live dof of every small component: solved exactly through the coarse space
    sf = np.flatnonzero(SMALL)
    dd = np.r_[sf, nf + sf]
    dd = dd[live[dd]]
    Zc = sp.csc_matrix((np.ones(len(dd)), (dd, np.arange(len(dd)))), shape=(n, len(dd)))
    if os.environ.get("CGAUGE", "0") == "1":
        blocks, nc_ = [], 0
        rr_, cc_, vv_ = [], [], []
        for comp_id in np.flatnonzero(CSIZE <= CAP):
            fs = np.flatnonzero(CC == comp_id)
            dofs = np.r_[fs, nf + fs]
            dofs = dofs[live[dofs]]
            g = (dofs < nf).astype(
                float
            )  # intercept gauge on the component's firm intercepts
            Bm = np.eye(len(dofs))
            if g.any():
                g /= np.linalg.norm(g)
                Uq = np.linalg.svd(Bm - np.outer(g, g))[0][:, : len(dofs) - 1]
            else:
                Uq = Bm
            for j in range(Uq.shape[1]):
                rr_.append(dofs)
                vv_.append(Uq[:, j])
                cc_.append(np.full(len(dofs), nc_))
                nc_ += 1
        Zc = (
            sp.csc_matrix(
                (np.concatenate(vv_), (np.concatenate(rr_), np.concatenate(cc_))),
                shape=(n, nc_),
            )
            if nc_
            else sp.csc_matrix((n, 0))
        )
        print(
            f"    condensed columns without component intercept gauges: {nc_}",
            flush=True,
        )
    print(
        f"    condensed small components: {int(np.sum(CSIZE <= CAP))} components, {len(sf)} firms, {len(dd)} dofs",
        flush=True,
    )
    Zy = sp.hstack([Zy, Zc]).tocsc()
print(
    f"    strength graph {t_strength:.2f}s; firms with an edge above θ: "
    + ", ".join(
        f"{th}: {int(np.sum(np.asarray((Fs > th).sum(axis=1)).ravel() > 0))}"
        for th in THETA
    ),
    flush=True,
)


def level2(Zl, theta, tau):
    """Second level: windows = a strong cluster plus its adjacent clusters (any edge), ≤ CAP2 firms; the
    same local test against the level-1 two-level map cut to the window (one-level surrogate balanced
    with the level-1 columns inside it). Returns the new columns."""
    CAP2 = int(os.environ.get("CAP2", "100"))
    wins = strong_windows(theta)
    core_of = np.full(nf, -1)
    for i, (core, _) in enumerate(wins):
        core_of[core] = i
    Zc = Zl.tocsc()
    col_firms = [
        np.unique(Zc.indices[Zc.indptr[j] : Zc.indptr[j + 1]] % nf)
        for j in range(Zc.shape[1])
    ]
    cols_of_firm = {}
    for j, fsj in enumerate(col_firms):
        for g in fsj:
            cols_of_firm.setdefault(int(g), []).append(j)
    new_cols, sizes = [], []
    for i, (core, _) in enumerate(wins):
        # adjacent clusters by strongest edge
        adj = {}
        for x in core:
            lo, hi = Fs.indptr[x], Fs.indptr[x + 1]
            for z, sv in zip(Fs.indices[lo:hi], Fs.data[lo:hi]):
                key = (
                    core_of[z] if core_of[z] >= 0 else -1 - z
                )  # a cluster, or a lone firm
                if key != i and (key not in adj or sv > adj[key]):
                    adj[key] = sv
        firms = set(core.tolist())
        for key in sorted(adj, key=adj.get, reverse=True):
            add = wins[key][0].tolist() if key >= 0 else [-1 - key]
            if len(firms) + len(add) > CAP2:
                continue
            firms.update(add)
        firms = np.array(sorted(firms))
        sizes.append(len(firms))
        idx = np.r_[firms, nf + firms]
        ix = idx[live[idx]]
        if len(ix) == 0:
            continue
        pos = {j: q for q, j in enumerate(ix)}
        fset = set(firms.tolist())
        inside = sorted(
            {
                j
                for g in firms
                for j in cols_of_firm.get(int(g), [])
                if set(col_firms[j].tolist()) <= fset
            }
        )
        Sw = S[ix][:, ix].toarray()
        M1w = surrogate(firms, ix)
        if inside:
            Zw = Zc[:, inside][ix].toarray()
            S0w = Zw.T @ Sw @ Zw
            ev, evec = np.linalg.eigh((S0w + S0w.T) / 2)
            ok = ev > 1e-12 * ev.max()
            S0wi = (evec[:, ok] / ev[ok]) @ evec[:, ok].T
            Qw = Zw @ S0wi @ Zw.T
            IQS = np.eye(len(ix)) - Qw @ Sw
            Mw = Qw + IQS @ M1w @ IQS.T
        else:
            Mw = M1w
        lam, Qm = np.linalg.eigh((Mw + Mw.T) / 2)
        R = Qm * np.sqrt(np.maximum(lam, 0))
        th, Yv = np.linalg.eigh(R.T @ Sw @ R)
        V = R @ Yv
        dS = np.diag(Sw)
        coreset = set(core.tolist())
        for k in np.flatnonzero(th < tau * tmax):
            v = V[:, k] / np.linalg.norm(V[:, k])
            if v @ Sw @ v <= 1e-12 * (v * v) @ dS:
                continue
            mass = np.zeros(nf)
            np.add.at(mass, ix % nf, v * v)
            if int(np.argmax(mass)) in coreset:
                new_cols.append((ix, v))
    rows = np.concatenate([a for a, _ in new_cols]) if new_cols else np.zeros(0, int)
    vals = np.concatenate([b for _, b in new_cols]) if new_cols else np.zeros(0)
    cid = (
        np.concatenate([np.full(len(a), q) for q, (a, _) in enumerate(new_cols)])
        if new_cols
        else np.zeros(0, int)
    )
    sz = np.array(sizes) if sizes else np.zeros(1)
    return (
        sp.csc_matrix((vals, (rows, cid)), shape=(n, len(new_cols))),
        float(sz.mean()),
        int(sz.max()),
    )


if os.environ.get("RELG", "0") == "1":
    Zg_ = (
        Zy if not CONDENSE else Zy[:, : Zy.shape[1] - Zc.shape[1]]
    ).tocsc()  # years + gauges, not the condensed dofs
    SZg_ = np.column_stack(
        [Sop(Zg_[:, j].toarray().ravel()) for j in range(Zg_.shape[1])]
    )
    Gg_ = Zg_.T @ SZg_
    ev_, evec_ = np.linalg.eigh((Gg_ + Gg_.T) / 2)
    ok_ = ev_ > 1e-12 * ev_.max()
    RELG = (SZg_, (evec_[:, ok_] / ev_[ok_]) @ evec_[:, ok_].T)
    print(f"    local energies relative to {Zg_.shape[1]} global columns", flush=True)
for theta in THETA:
    for tau in TAUS:
        t = time.time()
        Zl, nwin, smax, smean, t_win = local_space(tau, theta)
        tb = time.time() - t
        if os.environ.get("LEVEL2", "0") == "1":
            t2 = time.time()
            Z2, m2, x2 = level2(Zl, theta, tau)
            Mb, k = balanced(M1, sp.hstack([Zl, Zy]))
            report(f"  level 1 only θ={theta} τ={tau:.0e}", Mb, k)
            print(
                f"    level 2: +{Z2.shape[1]} columns, windows firms mean {m2:.0f} max {x2}, build {time.time() - t2:.2f}s",
                flush=True,
            )
            Zl = sp.hstack([Zl, Z2]).tocsc()
        if EXTR:
            ex_ = np.array(EXTR)
            print(
                f"      ‖buffer part‖/‖window part‖: median {np.median(ex_):.1e}, 99% {np.percentile(ex_, 99):.1e}, max {ex_.max():.1e}; >10: {int(np.sum(ex_ > 10))}",
                flush=True,
            )
        Mb, k = balanced(M1, sp.hstack([Zl, Zy]))
        report(
            f"strong θ={theta} τ={tau:.0e}",
            Mb,
            k,
            f"  build {tb:.2f}s (windows {nwin}, firms mean {smean:.0f} max {smax})",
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
