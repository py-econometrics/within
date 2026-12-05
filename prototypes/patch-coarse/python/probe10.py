"""Characterize the slowest modes of the current two-level map (sparse6 with CONDENSE=1).

python probe10.py <n_obs> <mobility> <spec>   env as sparse6 (THETA, TAUS, CONDENSE, PIVCHOL), KL, NMODES
Per slow Ritz vector: caller coefficients, mass by hop distance, truncation energy, body-gauge fit, energy by spells.
"""

import os
import sys

SRC = "/private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/sparse6.py"
lines = open(SRC).read().splitlines()
cut = next(i for i, l in enumerate(lines) if l.startswith("for theta in THETA"))
code = "\n".join(l for l in lines[:cut] if not l.startswith('report("V1'))
exec(compile(code, "sparse6_head", "exec"))

from scipy.sparse.csgraph import breadth_first_order, shortest_path  # noqa: E402

theta, tau = THETA[0], TAUS[-1]
Zl = local_space(tau, theta)[0]
Zall = sp.hstack([Zl, Zy]).tocsc()
Mb, k = balanced(M1, Zall)
print(f"    coarse {k} (local {Zl.shape[1]}), θ={theta} τ={tau:.0e}", flush=True)

# ---- Lanczos on K = M_bal S in ⟨·,·⟩_S, full reorthogonalization ----------------------------------
KL = int(os.environ.get("KL", "300"))
rng2 = np.random.default_rng(5)
v = Mb(Sop(np.where(live, rng2.standard_normal(n), 0.0)))
Sv = Sop(v)
nv = np.sqrt(v @ Sv)
V, SV, alpha, beta = [v / nv], [Sv / nv], [], []
for j in range(KL):
    wv = Mb(SV[-1])
    a_ = wv @ SV[-1]
    alpha.append(a_)
    wv = wv - a_ * V[-1] - (beta[-1] * V[-2] if beta else 0)
    Vm_, SVm_ = np.array(V), np.array(SV)
    for _ in range(2):
        wv -= Vm_.T @ (SVm_ @ wv)
    Sw = Sop(wv)
    b_ = np.sqrt(max(wv @ Sw, 0))
    if b_ < 1e-10 * abs(a_):
        print(f"    Lanczos breakdown at {j}: β {b_:.1e}")
        break
    beta.append(b_)
    V.append(wv / b_)
    SV.append(Sw / b_)
m_ = len(alpha)
Tm = np.diag(alpha) + np.diag(beta[: m_ - 1], 1) + np.diag(beta[: m_ - 1], -1)
th, Yt = np.linalg.eigh(Tm)
Vm = np.array(V[:m_]).T
tk = th.max()
resid = np.abs(beta[m_ - 1] * Yt[-1, :]) if len(beta) >= m_ else np.zeros(m_)
print(
    f"    Lanczos {m_}: θmax {tk:.3f}; smallest θ/θmax: "
    + " ".join(f"{t / tk:.1e}" for t in th[:10]),
    flush=True,
)

# ---- structure: graphs, spells, bodies -------------------------------------------------------------
Fa = Fs.copy()
Fa.data[:] = 1.0
Fa = Fa.tocsr()
Est = Fs.copy()
Est.data = (Est.data > theta).astype(float)
Est.eliminate_zeros()
brk = np.r_[True, (w[1:] != w[:-1]) | (f[1:] != f[:-1])]
sid = np.cumsum(brk) - 1
ns_ = sid[-1] + 1
slen = np.bincount(sid)
sw_, sf_ = w[brk], f[brk]
nfw = np.zeros(nw, int)
np.add.at(nfw, sw_, 1)
s_mover = nfw[sw_] > 1
ze_ = (wz - wz.mean()) / max(wz.std(), 1e-12)
Rg = np.c_[np.ones(N), ze_, np.ones(N), ze_]
Gs_ = np.zeros((ns_, 4, 4))
np.add.at(Gs_, sid, Rg[:, :, None] * Rg[:, None, :])
gv_ = np.linalg.eigvalsh(Gs_)
srank = (gv_ > 1e-4 * gv_[:, -1:]).sum(axis=1)

src = open(
    "/Users/kristof/Projects/within/.compressed/structural-deflation/prototype/scale2.py"
).read()
part = src[
    src.index("# ---- spells in the exactly shared limit") : src.index(
        "# ---- local null vectors"
    )
]
env = dict(
    np=np,
    sp=sp,
    connected_components=connected_components,
    os=os,
    time=time,
    T0=time.time(),
    TAU=1e-2,
    NCUT=1e-9,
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
exec(compile(part, "scale2_bodies", "exec"), env)
broot, Tb = env["root"][nw:], env["T"][nw:]
bsize = np.bincount(np.unique(broot, return_inverse=True)[1])
_, binv = np.unique(broot, return_inverse=True)
print(
    f"    bodies: {len(bsize)}; firms in bodies of size ≥2: {np.sum(bsize[binv] >= 2)}; largest {bsize.max()}",
    flush=True,
)
me_, se_ = wz.mean(), max(wz.std(), 1e-12)

NMODES = int(os.environ.get("NMODES", "4"))
for kk in range(NMODES):
    x = Vm @ Yt[:, kk]
    x = x / np.linalg.norm(x)
    Ex = x @ Sop(x)
    mass = x[:nf] ** 2 + x[nf : 2 * nf] ** 2
    ysh = np.sum(x[2 * nf :] ** 2)
    order = np.argsort(mass)[::-1]
    cm = np.cumsum(mass[order]) / mass.sum()
    h0 = order[0]
    print(
        f"\n  ── mode {kk}: θ/θmax(M1) {th[kk] / tmax:.1e} (res {resid[kk] / tmax:.0e}), Rayleigh vᵀSv/vᵀv {Ex:.2e}, year mass {ysh:.2e}, "
        f"mass on condensed firms {mass[SMALL].sum() / mass.sum():.2f}, comp of heaviest {CSIZE[CC[order[0]]]}"
    )
    print(
        "     mass outside top-k firms: "
        + "  ".join(
            f"k={q}: {1 - cm[min(q, nf) - 1]:.1e}"
            for q in (1, 3, 6, 10, 20, 50, 100, 300, 1000)
        )
    )
    # caller coefficients and shared-coordinate gauge per firm
    bcoef = np.where(fnorm > 0, x[nf : 2 * nf] / np.where(fnorm > 0, fnorm, 1), 0)
    acoef = x[:nf] - bcoef * fmean
    g0, g1 = acoef + bcoef * me_, bcoef * se_
    print(
        f"     top firms (firm: mass, a, b, body size, strong-comp size, rows, movers' spells):"
    )
    nsc, scomp = connected_components(Est, directed=False)
    ssz = np.bincount(scomp)
    for q in order[:8]:
        rows = np.flatnonzero(f == q)
        sp_q = np.unique(sid[rows])
        print(
            f"       {q:6d}: {mass[q] / mass.sum():.3f}  a {acoef[q]:+.3e}  b {bcoef[q]:+.3e}  body {bsize[binv[q]]:4d}  "
            f"strong {ssz[scomp[q]]:4d}  rows {len(rows):3d}  spells {len(sp_q)} (movers {int(s_mover[sp_q].sum())}, len1 {int((slen[sp_q] == 1).sum())})"
        )
    # mass by hop distance from the heaviest firm: any edge, and strong edges only
    for name, Gr in (("any", Fa), ("strong", Est)):
        dist = shortest_path(Gr, unweighted=True, indices=h0, directed=False)
        prof = [mass[dist == r].sum() / mass.sum() for r in range(8)]
        print(
            f"     mass by hops ({name:6s}): "
            + " ".join(f"{p:.1e}" for p in prof)
            + f"  unreachable {mass[~np.isfinite(dist)].sum() / mass.sum():.1e}"
        )
    dist = shortest_path(Fa, unweighted=True, indices=h0, directed=False)
    # truncation at radius r: (D) zero outside, years refit; (G) + refit along years and the global columns;
    # (H) harmonic extension: outside dofs minimise the energy (S_OO u = −S_OB v_B), i.e. the Schur complement
    import scipy.sparse.linalg as spl

    Zg_ = Zy[:, : ny + (1 if os.environ.get("GAUGE", "1") == "1" else 0)].toarray()
    SZg_ = np.column_stack([Sop(Zg_[:, j]) for j in range(Zg_.shape[1])])
    Ggg = Zg_.T @ SZg_
    out = []
    for r in (0, 1, 2, 3, 4):
        ball = np.flatnonzero(dist <= r)
        inb = np.zeros(n, bool)
        inb[ball] = True
        inb[nf + ball] = True
        xr = np.where(inb, x, 0.0)
        Sx = Sop(xr)
        c = np.linalg.lstsq(Ggg, -Zg_.T @ Sx, rcond=1e-12)[0]
        xg = xr + Zg_ @ c
        Eg = xg @ Sop(xg) / (xg @ xg)
        Ed = xr @ Sx / (xr @ xr)
        O = np.flatnonzero(live & ~inb)
        B = np.flatnonzero(inb & live)
        Soo = S[O][:, O].tocsc() + sp.diags(1e-12 * d[O])
        u = spl.spsolve(Soo, -(S[O][:, B] @ x[B]))
        xh = xr.copy()
        xh[O] = u
        Eh = xh @ Sop(xh) / (xh @ xh)
        out.append(
            f"r={r} ({len(ball)}f): D {Ed / Ex:.0e} G {Eg / Ex:.0e} H {Eh / Ex:.1e} (cos {abs(xh @ x) / np.linalg.norm(xh):.2f})"
        )
    print("     truncated Rayleigh / mode's:  " + "  ".join(out))
    # body-gauge fit: per body, least-squares body gauge g with T[firm] g ≈ (g0, g1), mass-weighted
    top90 = order[: int(np.searchsorted(cm, 0.9) + 1)]
    bodies = np.unique(binv[top90])
    fit = []
    for bb in bodies[:6]:
        fs = np.flatnonzero(binv == bb)
        A_ = np.vstack([Tb[q] for q in fs])
        y_ = np.concatenate([[g0[q], g1[q]] for q in fs])
        gg = np.linalg.lstsq(A_, y_, rcond=1e-9)[0]
        rel = np.linalg.norm(A_ @ gg - y_) / max(np.linalg.norm(y_), 1e-300)
        fit.append(
            f"body {len(fs)} firms, mass {mass[fs].sum() / mass.sum():.2f}, misfit {rel:.1e}"
        )
    print(f"     top-90% firms {len(top90)} in {len(bodies)} bodies: " + "; ".join(fit))
    # energy by spells
    res_ = proj(Dk @ x)
    e_s = np.bincount(sid, res_ * res_, ns_)
    so = np.argsort(e_s)[::-1]
    ce = np.cumsum(e_s[so]) / e_s.sum()
    t90 = so[: int(np.searchsorted(ce, 0.9) + 1)]
    wg = e_s[t90] / e_s[t90].sum()
    wk = np.unique(sw_[t90])
    print(
        f"     energy: 90% in {len(t90)} spells of {len(wk)} workers; weights: len1 {np.sum(wg * (slen[t90] == 1)):.2f}, "
        f"rank≤1 {np.sum(wg * (srank[t90] <= 1)):.2f}, mover {np.sum(wg * s_mover[t90]):.2f}; "
        f"spells' firms in top-90% mass {np.mean(np.isin(sf_[t90], top90)):.2f}; spell firms' hop dist median {np.median(dist[sf_[t90]]):.0f}"
    )
    # is the energy carried by the shared-limit residual (fz − wz) or by the structure?
    xs = x.copy()
    xs[2 * nf :] = 0
    print(f"     energy with years zeroed / with: {xs @ Sop(xs) / Ex:.2e}")
