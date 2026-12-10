"""#668 step 1: what must a coarse space capture? The spectrum of main's one-level Schwarz, M⁻¹S.

    uv run --with numpy --with scipy python spectrum.py <panel dir> <out prefix>

A model of within's operator, dense, for panels of up to ~25k kept DOFs:
  - S: the exact Schur complement after eliminating the term with the most coefficients (tie: the last),
    every term in the orthogonal basis of 6.2 (intercept; slope centred on the level's weighted mean
    and normalised), restricted to live DOFs (diag(S) > 1e-10 of the column's own norm);
  - M⁻¹: within's subdomains (`Gramian::pair_blocks`, `level_blocks`): every pair of kept channels of
    different terms with G's width-2 block; every kept channel with each eliminated channel, with the
    pair's complement onto the kept channel; one subdomain over the level blocks of S; partition of
    unity 1/√c. Local solves are EXACT pseudo-inverses (within approximates them with approx-chol).
  - no shift, no ridge: S's kernel is found as eigenvalues below 1e-9 λmax and reported separately.

What it reports:
  - the spectrum of M⁻¹S on S's range: κ, how many eigenvalues lie below λmax·τ;
  - the deflation ceiling: CG iterations (stop 1e-8 on the preconditioned residual) when the k
    slowest eigenvectors are solved exactly, the best any coarse space of dimension k can do.
    Computed in the eigenbasis, where PCG with M on S is CG on diag(λ): exact, O(p) per iteration;
  - the structure of the slowest modes: energy share per channel, participation ratio, the number of
    DOFs that hold 90% of the energy.
"""

import os
import sys
import time

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

d, out = sys.argv[1], sys.argv[2]
NV = int(os.environ.get("NV", "600"))
LVTOL = float(
    os.environ.get("LVTOL", "1e-10")
)  # pseudo-inverse cut of the level blocks
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


meta = open(f"{d}/meta.txt").read().split("\n")
nt = int(meta[0])
codes, slopes = [], []
for k in range(nt):
    codes.append(np.fromfile(f"{d}/t{k}.u32", dtype="<u4").astype(np.int64))
    has = meta[1 + k].split()[1] == "1"
    slopes.append(np.fromfile(f"{d}/t{k}.slope.f64", dtype="<f8") if has else None)
yresp = np.fromfile(f"{d}/resp.f64", dtype="<f8")
n = len(yresp)
try:
    w = np.fromfile(f"{d}/weights.f64", dtype="<f8")
except FileNotFoundError:
    w = np.ones(n)
rows = np.arange(n)

# Channels in the orthogonal basis.
chan = []  # (term, kind, n_levels, load)
for k in range(nt):
    lv = codes[k]
    L = int(lv.max()) + 1
    chan.append((k, "int", L, np.ones(n)))
    if slopes[k] is not None:
        z = slopes[k]
        sw = np.bincount(lv, weights=w, minlength=L)
        zbar = np.bincount(lv, weights=w * z, minlength=L) / np.maximum(sw, 1e-300)
        cz = z - zbar[lv]
        nrm = np.sqrt(np.bincount(lv, weights=w * cz * cz, minlength=L))
        ok = nrm > 1e-12 * np.maximum(
            1.0, np.sqrt(np.bincount(lv, weights=w * z * z, minlength=L))
        )
        chan.append(
            (k, "slope", L, np.where(ok[lv], cz / np.where(ok, nrm, 1.0)[lv], 0.0))
        )

coef = [sum(c[2] for c in chan if c[0] == k) for k in range(nt)]
e = max(range(nt), key=lambda k: (coef[k], k))
kc = [c for c in range(len(chan)) if chan[c][0] != e]
ec = [c for c in range(len(chan)) if chan[c][0] == e]


def D(cs):
    offs = np.cumsum([0] + [chan[c][2] for c in cs])
    ii = np.concatenate([rows] * len(cs))
    jj = np.concatenate([offs[i] + codes[chan[c][0]] for i, c in enumerate(cs)])
    vv = np.concatenate([chan[c][3] for c in cs])
    return sp.csr_matrix((vv, (ii, jj)), shape=(n, offs[-1])), offs


Dk, koff = D(kc)
De, eoff = D(ec)
Wd = sp.diags(w)
Gkk = (Dk.T @ Wd @ Dk).tocsr()
Cke = (Dk.T @ Wd @ De).tocsr()
ge = np.asarray(
    (De.multiply(De).T @ w)
).ravel()  # e's block is diagonal in the orthogonal basis
gp = np.where(ge > 1e-12 * ge.max(), 1.0 / np.where(ge > 0, ge, 1.0), 0.0)
S = (Gkk - Cke @ sp.diags(gp) @ Cke.T).tocsr()
b = Dk.T @ (w * yresp) - Cke @ (gp * (De.T @ (w * yresp)))

dS = S.diagonal()
live = np.flatnonzero(dS > 1e-10 * Gkk.diagonal())
p = len(live)
pos = -np.ones(S.shape[0], dtype=np.int64)
pos[live] = np.arange(p)
dof_chan = np.concatenate([np.full(chan[c][2], i) for i, c in enumerate(kc)])[live]
dof_level = np.concatenate([np.arange(chan[c][2]) for c in kc])[live]
labels = [f"t{chan[c][0]}.{chan[c][1]}" for c in kc]
log(
    f"{d.rstrip('/').split('/')[-1]}: n {n}, eliminated t{e} ({coef[e]} coefs), kept {labels}, live DOFs {p}"
)


def kcols(i):
    """Kept-channel i's global (pre-live) indices."""
    return np.arange(koff[i], koff[i + 1])


# Subdomains: (global kept indices, sparse operator on them).
subs = []
for a in range(len(kc)):
    for c2 in range(a + 1, len(kc)):
        if chan[kc[a]][0] != chan[kc[c2]][0]:
            idx = np.concatenate([kcols(a), kcols(c2)])
            subs.append(("pair " + labels[a] + "×" + labels[c2], idx, Gkk[idx][:, idx]))
for a in range(len(kc)):
    idx = kcols(a)
    for j, c in enumerate(ec):
        ej = np.arange(eoff[j], eoff[j + 1])
        Ccj = Cke[idx][:, ej]
        op = Gkk[idx][:, idx] - Ccj @ sp.diags(gp[ej]) @ Ccj.T
        subs.append((f"compl {labels[a]}|t{e}.{chan[c][1]}", idx, op))
lvl_terms = [
    k for k in range(nt) if k != e and sum(1 for c in kc if chan[c][0] == k) > 1
]
if lvl_terms:
    # S restricted to entries within one level of one term.
    gi = np.concatenate([kcols(i) for i, c in enumerate(kc) if chan[c][0] in lvl_terms])
    key = np.full(S.shape[0], -1, dtype=np.int64)
    for i, c in enumerate(kc):
        if chan[c][0] in lvl_terms:
            key[kcols(i)] = chan[c][0] * 10**9 + np.arange(chan[c][2])
    Sl = S[gi][:, gi].tocoo()
    m = key[gi][Sl.row] == key[gi][Sl.col]
    subs.append(
        (
            "levels",
            gi,
            sp.csr_matrix((Sl.data[m], (Sl.row[m], Sl.col[m])), shape=Sl.shape),
        )
    )

# Windows (WIN=k): one subdomain per level of a slope term, the level and its k strongest neighbours
# among that term's levels, every live channel, with S's own block (width > 2, bounded size).
PART = int(
    os.environ.get("PART", "0")
)  # non-overlapping clusters of at most PART levels
WIN = int(os.environ.get("WIN", "0")) or (1 if PART else 0)
HOPS = int(os.environ.get("HOPS", "1"))  # window radius in hops over the level graph
COMBINE = os.environ.get("COMBINE", "add")
THETA = float(os.environ.get("THETA", "1"))
WINW = os.environ.get(
    "WINW", "one"
)  # window weights: "one" (plain additive) or "pou" (main's 1/√c)
if WIN and lvl_terms:
    node = np.full(S.shape[0], -1, dtype=np.int64)
    base, nn = {}, 0
    for t in lvl_terms:
        base[t] = nn
        nn += chan[next(c for c in kc if chan[c][0] == t)][2]
    for i, c in enumerate(kc):
        if chan[c][0] in lvl_terms:
            node[kcols(i)] = base[chan[c][0]] + np.arange(chan[c][2])
    isd = np.where(dS > 0, 1.0 / np.sqrt(np.where(dS > 0, dS, 1.0)), 0.0)
    Sc = S.tocoo()
    m = (node[Sc.row] >= 0) & (node[Sc.col] >= 0) & (node[Sc.row] != node[Sc.col])
    Agg = sp.csr_matrix(
        (
            np.abs(Sc.data[m]) * isd[Sc.row[m]] * isd[Sc.col[m]],
            (node[Sc.row[m]], node[Sc.col[m]]),
        ),
        shape=(nn, nn),
    )
    Agg.sum_duplicates()
    order = np.argsort(node, kind="stable")
    starts = np.searchsorted(node[order], np.arange(nn + 1))
    if PART:
        # Non-overlapping clusters: seed the first unassigned level, grow breadth first along the
        # strongest couplings among unassigned levels, at most PART levels; every level in one window.
        cl = -np.ones(nn, dtype=np.int64)
        ncl = 0
        for seed in range(nn):
            if cl[seed] >= 0:
                continue
            cl[seed] = ncl
            members, front = [seed], [seed]
            while front and len(members) < PART:
                nxt = []
                for u in front:
                    ua, uz = Agg.indptr[u], Agg.indptr[u + 1]
                    for h in Agg.indices[ua:uz][np.argsort(-Agg.data[ua:uz])]:
                        if cl[h] < 0 and len(members) < PART:
                            cl[h] = ncl
                            members.append(h)
                            nxt.append(h)
                front = nxt
            idx = np.concatenate([order[starts[h] : starts[h + 1]] for h in members])
            idx = idx[pos[idx] >= 0]
            if len(idx):
                subs.append(("win", idx, S[idx][:, idx]))
            ncl += 1
    for g in range(nn if not PART else 0):
        a, z = Agg.indptr[g], Agg.indptr[g + 1]
        if HOPS <= 1:
            win = [g, *Agg.indices[a:z][np.argsort(-Agg.data[a:z])[:WIN]]]
        else:  # breadth first to HOPS hops, strongest first, at most WIN levels
            win, front, seen = [g], [g], {g}
            for _ in range(HOPS):
                nxt = []
                for u in front:
                    ua, uz = Agg.indptr[u], Agg.indptr[u + 1]
                    for h in Agg.indices[ua:uz][np.argsort(-Agg.data[ua:uz])]:
                        if h not in seen and len(win) < WIN:
                            seen.add(h)
                            win.append(h)
                            nxt.append(h)
                front = nxt
        idx = np.concatenate([order[starts[h] : starts[h + 1]] for h in win])
        idx = idx[pos[idx] >= 0]
        if len(idx):
            subs.append(("win", idx, S[idx][:, idx]))

# Partition of unity over live DOFs.
cnt = np.zeros(p)
local = []
for name, idx, op in subs:
    keep = pos[idx] >= 0
    li = pos[idx][keep]
    opl = op[keep][:, keep].tocsr()
    local.append((name, li, opl))
    if name != "win" or WINW == "pou":
        cnt[li] += 1
assert (cnt > 0).all()
om = 1.0 / np.sqrt(cnt)

# M⁻¹ dense, every local solve an exact pseudo-inverse, component by component.
Minv = np.zeros((p, p))
Wwin = np.zeros((p, p)) if WIN else None
seq_wins = []  # COMBINE=seq: (DOFs, exact local inverse) per window component, applied in order  # the windows' part, combined with main's below
for name, li, opl in local:
    ncomp, lab = connected_components(opl, directed=False)
    big = 0
    for comp in range(ncomp):
        ci = np.flatnonzero(lab == comp)
        blk = opl[ci][:, ci].toarray()
        lam, Q = la.eigh(blk)
        keep = lam > (LVTOL if name == "levels" else 1e-10) * max(lam.max(), 1e-300)
        Qk = Q[:, keep] / np.sqrt(lam[keep])
        g = li[ci]
        wg = om[g] if name != "win" or WINW == "pou" else np.ones(len(g))
        Bl = (Qk * wg[:, None]).astype(np.float64)
        if name == "win" and COMBINE == "seq":
            seq_wins.append((g, Bl @ Bl.T))
        else:
            (Wwin if name == "win" and COMBINE != "add" else Minv)[np.ix_(g, g)] += (
                Bl @ Bl.T
            )
        big = max(big, len(ci))
    if name != "win":
        log(f"  subdomain {name}: {len(li)} DOFs, {ncomp} components, largest {big}")
if WIN:
    wl = [len(li) for name, li, _ in local if name == "win"]
    log(f"  windows (k={WIN}): {len(wl)}, DOFs mean {np.mean(wl):.1f} max {max(wl)}")

# COMBINE: "add" windows inside the additive sum (as before); "damp" M⁻¹ = M_main⁻¹ + θW;
# "mult" the symmetric multiplicative sweep θW, then M_main, then θW: I − BS = (I−θWS)(I−MS)(I−θWS).
# θ = 1/λmax(WS), so the window sweep is a contraction in the S-norm.
if WIN and COMBINE == "seq":
    # Symmetric multiplicative Schwarz: every window an exact S-orthogonal correction, one after
    # another (forward), then M_main, then the windows backward. No θ. B is formed column by column:
    # X = B·I, with the residual Rm = I − S X kept up to date row-sparsely.
    Sc_ = S[live][:, live].tocsc()
    Sr_ = Sc_.tocsr()
    prep = []
    for g, Bw in seq_wins:
        rows = np.unique(Sc_[:, g].indices)
        prep.append((g, Bw, rows, Sr_[rows][:, g].toarray()))
    work = sum(len(g) * len(rows) for g, _, rows, _ in prep)
    store = sum(len(g) ** 2 for g, _, _, _ in prep)
    log(
        f"sweep cost: one pass touches {work / Sc_.nnz:.1f}× nnz(S); window inverses hold {store / n:.1f} values per obs; windows per firm DOF {np.mean([0]) if False else sum(len(g) for g, *_ in prep) / p:.1f}"
    )
    X = np.zeros((p, p))
    Rm = np.eye(p)

    def win_step(g, Bw, rows, Srg):
        dX = Bw @ Rm[g, :]
        X[g, :] += dX
        Rm[rows, :] -= Srg @ dX

    for t in prep:
        win_step(*t)
    dX = Minv @ Rm
    X += dX
    Rm -= Sr_ @ dX
    del dX
    for t in reversed(prep):
        win_step(*t)
    log(
        f"seq sweep formed over {len(prep)} window blocks; asymmetry {np.abs(X - X.T).max() / np.abs(X).max():.1e}"
    )
    Minv = (X + X.T) / 2
    del X, Rm, Wwin
elif WIN and COMBINE != "add":
    Sl_ = S[live][:, live]
    v = np.random.default_rng(1).standard_normal(p)
    for _ in range(60):
        v = Wwin @ (Sl_ @ v)
        lw = np.linalg.norm(v)
        v /= lw
    theta = THETA / lw
    log(f"λmax(WS) ≈ {lw:.2f}, θ = {theta:.3g}")
    Wwin *= theta
    if COMBINE == "damp":
        Minv += Wwin
    else:
        SW = Sl_ @ Wwin  # S W, dense
        B12 = Minv + Wwin - Minv @ SW  # W first, then M
        Minv = B12 + Wwin - Wwin @ (Sl_ @ B12)  # then W again
        Minv = (Minv + Minv.T) / 2
        del SW, B12
    del Wwin

# L with M⁻¹ = L Lᵀ.
try:
    Lf = la.cholesky(Minv, lower=True)
    log("M⁻¹ positive definite (Cholesky)")
except la.LinAlgError:
    lam, Q = la.eigh(Minv)
    keep = lam > 1e-12 * lam.max()
    log(f"M⁻¹ singular: rank {keep.sum()} of {p}")
    Lf = Q[:, keep] * np.sqrt(lam[keep])
    del Q
del Minv

Sd = S[live][:, live].toarray()
C = Sd @ Lf
del Sd
C = Lf.T @ C
C = (C + C.T) / 2
log("C = Lᵀ S L formed; eigh")
lam, Y = la.eigh(C, overwrite_a=True, driver="evd")
del C
lmax = lam[-1]
ker = lam < 1e-9 * lmax
nk = int(ker.sum())
log(
    f"eigh done; kernel {nk}, gap: largest kernel {lam[ker].max() / lmax if nk else 0:.1e}, smallest range {lam[~ker][0] / lmax:.2e}"
)

bl = b[live]
beta = Y.T @ (Lf.T @ bl)
rng = np.random.default_rng(0)
xr = rng.standard_normal(p)
beta_r = Y.T @ (Lf.T @ (S[live][:, live] @ xr))  # a random right-hand side in S's range


def cg_iters(lam_r, beta_r_, nb, tol=1e-8, maxit=20000):
    if len(lam_r) == 0 or np.linalg.norm(beta_r_) <= tol * nb:
        return 0
    x = np.zeros_like(beta_r_)
    r = beta_r_.copy()
    q = r.copy()
    rr = r @ r
    for it in range(1, maxit + 1):
        Aq = lam_r * q
        a = rr / (q @ Aq)
        x += a * q
        r -= a * Aq
        rr2 = r @ r
        if np.sqrt(rr2) <= tol * nb:
            return it
        q = r + (rr2 / rr) * q
        rr = rr2
    return f">{maxit}"


# The library's certified stop (chapter 5.3): ‖r‖ ≤ tol‖b‖ or ‖A_rᵀr‖/(ν‖r‖) ≤ tol, ν = √max S_jj.
# In eigencoordinates c (x = L Y c): gradient g = L⁻ᵀ Y (β − Λc); ‖r‖² = ‖r*‖² + Σ (β−λc)²/λ.
assert Lf.shape[0] == Lf.shape[1], "certified stop needs M⁻¹ definite"
nu = np.sqrt(dS[live].max())
Gm = la.solve_triangular(Lf, Y[:, ~ker], trans="T", lower=True)
rb = np.sqrt(w) * (yresp - De @ (gp * (De.T @ (w * yresp))))
bn_resp = np.linalg.norm(rb)
bn_rand = np.sqrt(xr @ (S[live][:, live] @ xr))


def cg_certified(lr_all, beta_all, k, bn, rs2, tol=1e-8, maxit=20000):
    """Iterations to the certified stop, the k slowest eigenvectors solved exactly."""
    lr_, G_ = lr_all[k:], Gm[:, k:]
    r = beta_all[k:].copy()  # β − λc on the rest, c = 0 at the start

    def stop(r):
        rn = np.sqrt(rs2 + (r * r / lr_).sum())
        return rn <= tol * bn or np.linalg.norm(G_ @ r) <= tol * nu * rn

    if stop(r):
        return 0
    q = r.copy()
    rr = r @ r
    for it in range(1, maxit + 1):
        Aq = lr_ * q
        a = rr / (q @ Aq)
        r -= a * Aq
        if (it <= 200 or it % 10 == 0) and stop(r):
            return it
        rr2 = r @ r
        q = r + (rr2 / rr) * q
        rr = rr2
    return f">{maxit}"


def pcg_real(bt, bn, resid2, tol=1e-8, maxit=40000):
    """Real PCG on sparse S with B = Lf Lfᵀ, ordinary coordinates, the certified stop (5.3)."""
    Sl = S[live][:, live].tocsr()
    x = np.zeros(p)
    g = bt.copy()  # gradient A_rᵀr = b̃ − S x
    z = Lf @ (Lf.T @ g)
    q = z.copy()
    gz = g @ z
    for it in range(1, maxit + 1):
        Sq = Sl @ q
        a = gz / (q @ Sq)
        x += a * q
        g -= a * Sq
        rn = np.sqrt(max(resid2(x, Sl), 0.0))
        if rn <= tol * bn or np.linalg.norm(g) <= tol * nu * rn:
            return it
        z = Lf @ (Lf.T @ g)
        gz2 = g @ z
        q = z + (gz2 / gz) * q
        gz = gz2
    return f">{maxit}"


if os.environ.get("REALPCG") == "1":
    Sl0 = S[live][:, live]
    bt_resp = b[live]
    bt_rand = Sl0 @ xr
    its_resp = pcg_real(
        bt_resp, bn_resp, lambda x, Sl: bn_resp**2 - 2 * bt_resp @ x + x @ (Sl @ x)
    )
    its_rand = pcg_real(bt_rand, bn_rand, lambda x, Sl: (x - xr) @ (Sl @ (x - xr)))
    print(
        f"REAL PCG (certified stop, no coarse space): response {its_resp}, random {its_rand}"
    )

lr = lam[~ker]
Yr_beta, Yr_beta_r = beta[~ker], beta_r[~ker]
nb, nbr = np.linalg.norm(Yr_beta), np.linalg.norm(Yr_beta_r)
log(
    f"rhs share in kernel: response {np.linalg.norm(beta[ker]) / np.linalg.norm(beta):.1e}, random {np.linalg.norm(beta_r[ker]) / np.linalg.norm(beta_r):.1e}"
)

pr = len(lr)
print(
    f"\nSPECTRUM of M⁻¹S on range: dim {pr}, λmax {lmax:.3e}, λmin {lr[0]:.3e}, κ {lmax / lr[0]:.3e}"
)
print(
    "  λ_k/λmax for k = "
    + "  ".join(
        f"{k}:{lr[k - 1] / lmax:.1e}"
        for k in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
        if k <= pr
    )
)
print(
    "  count below τ·λmax: "
    + "  ".join(
        f"τ={t:.0e}:{int((lr < t * lmax).sum())}"
        for t in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5)
    )
)
print(
    "\nDEFLATION CEILING: CG iterations with the k slowest eigenvectors solved exactly (response / random rhs)"
)
ks = [k for k in (0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if k < pr]
print(
    "  "
    + "  ".join(
        f"k={k}:{cg_iters(lr[k:], Yr_beta[k:], nb)}/{cg_iters(lr[k:], Yr_beta_r[k:], nbr)}"
        for k in ks
    )
)
rs2_resp = max(bn_resp**2 - (beta[~ker] ** 2 / lr).sum(), 0.0)
print(
    f"  certified stop (5.3), ‖r*‖/‖b‖ = {np.sqrt(rs2_resp) / bn_resp:.2e} on the response:"
)
print(
    "  "
    + "  ".join(
        f"k={k}:{cg_certified(lr, beta[~ker], k, bn_resp, rs2_resp)}/{cg_certified(lr, beta_r[~ker], k, bn_rand, 0.0)}"
        for k in ks
    )
)
print("  κ after deflating k: " + "  ".join(f"k={k}:{lmax / lr[k]:.1e}" for k in ks))

# Structure of the slowest modes.
nv = min(NV, pr)
Yv = Y[:, ~ker][:, :nv]
V = Lf @ Yv
dl = S.diagonal()[live]
E = V * V * dl[:, None]
E /= E.sum(axis=0, keepdims=True)
prt = 1.0 / (E * E).sum(axis=0)
Es = -np.sort(-E, axis=0)
n90 = (np.cumsum(Es, axis=0) < 0.9).sum(axis=0) + 1
rq = lr[:nv] / (V * V * dl[:, None]).sum(axis=0)  # vᵀSv / vᵀdiag(S)v, as vᵀSv = λ
share = np.stack([E[dof_chan == i].sum(axis=0) for i in range(len(labels))])
print(
    f"\nSLOWEST MODES (energy v_j² S_jj): participation ratio, DOFs holding 90%, share per channel {labels}"
)
for j in list(range(min(20, nv))) + [k for k in (30, 50, 100, 200, 400) if k < nv]:
    print(
        f"  mode {j:4}: λ/λmax {lr[j] / lmax:.2e}  vSv/vDv {rq[j]:.1e}  PR {prt[j]:8.1f}  n90 {n90[j]:6}  "
        + "  ".join(f"{s:.2f}" for s in share[:, j])
    )

np.savez_compressed(
    out + ".npz",
    lam=lam,
    kernel=ker,
    V=V,
    beta=beta,
    beta_r=beta_r,
    live=live,
    dof_chan=dof_chan,
    dof_level=dof_level,
    labels=np.array(labels),
    eliminated=e,
)
log(f"saved {out}.npz")
