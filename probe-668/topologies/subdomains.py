"""#668 reframe: which width-2 subdomain sets fix Schwarz's slow mode on slope panels? A model, not within.

    uv run --with numpy --with scipy python subdomains.py <panel dir> [set ...]

The normal matrix S̃ = D̃ᵀ W D̃ in within's orthogonal basis (per level: intercept kept, slope centred
on the level's weighted mean and normalised, 6.2), solved by PCG with additive Schwarz
M = Σ Pᵢ (Pᵢᵀ S̃ Pᵢ)⁻¹ Pᵢᵀ, every local block factored exactly (sparse LU, ridge 1e-9 relative to its
no ridge: S itself is shifted by 1e-10 of its diagonal). Plain sum, no partition of unity, no term eliminated: within's own
counts differ; the sets are compared with one another. Stop at ‖r‖ ≤ 1e-8 ‖b‖, cap 5000.

Sets (a term "with slope" has channels int and slope; "other channel" = any channel of another term):
  main     cross-term channel pairs in the orthogonal basis, and each slope term's level blocks
  raw      cross-term channel pairs in the raw basis (intercept 1, slope z), and the level blocks
  both     main ∪ raw
  combo    main, plus (int/√w ± slope, other channel) for every slope term, orthogonal basis
  ceiling  main, plus (int, slope, other channel) for every slope term: factor width 3, does not scale
"""

import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

d = sys.argv[1]
import os
TRACE = os.environ.get("TRACE") == "1"
SETS = sys.argv[2:] or ["main", "raw", "both", "combo", "ceiling"]

meta = open(f"{d}/meta.txt").read().split("\n")
nt = int(meta[0])
codes, slopes = [], []
for k in range(nt):
    codes.append(np.fromfile(f"{d}/t{k}.u32", dtype="<u4").astype(np.int64))
    has = meta[1 + k].split()[1] == "1"
    slopes.append(np.fromfile(f"{d}/t{k}.slope.f64", dtype="<f8") if has else None)
y = np.fromfile(f"{d}/resp.f64", dtype="<f8")
n = len(y)
try:
    w = np.fromfile(f"{d}/weights.f64", dtype="<f8")
except FileNotFoundError:
    w = np.ones(n)

# Channels: for each term, its intercept then (if any) its slope; one column per level each.
chan = []  # (term, kind) with kind "int" or "slope"
off = []
p = 0
for k in range(nt):
    L = int(codes[k].max()) + 1
    for kind in (["int", "slope"] if slopes[k] is not None else ["int"]):
        chan.append((k, kind, L))
        off.append(p)
        p += L

# Raw and orthogonal loadings per observation and channel, and T: raw coefficients -> orthogonal.
rows = np.arange(n)
load_raw, load_orth = [], []
Ti, Tj, Tv = [], [], []
for c, (k, kind, L) in enumerate(chan):
    lv = codes[k]
    if kind == "int":
        load_raw.append(np.ones(n))
        load_orth.append(np.ones(n))
        Ti += list(off[c] + np.arange(L)); Tj += list(off[c] + np.arange(L)); Tv += [1.0] * L
    else:
        z = slopes[k]
        sw = np.bincount(lv, weights=w, minlength=L)
        zbar = np.bincount(lv, weights=w * z, minlength=L) / np.maximum(sw, 1e-300)
        cz = z - zbar[lv]
        nrm = np.sqrt(np.bincount(lv, weights=w * cz * cz, minlength=L))
        ok = nrm > 1e-12 * np.maximum(1.0, np.sqrt(np.bincount(lv, weights=w * z * z, minlength=L)))
        u = np.where(ok[lv], cz / np.where(ok, nrm, 1.0)[lv], 0.0)
        load_raw.append(z)
        load_orth.append(u)
        ci = off[c - 1]  # this term's intercept channel
        # raw slope column z·1_l = zbar_l·(int_l) + nrm_l·(orth slope_l)
        Ti += list(ci + np.arange(L)); Tj += list(off[c] + np.arange(L)); Tv += list(zbar)
        Ti += list(off[c] + np.arange(L)); Tj += list(off[c] + np.arange(L)); Tv += list(np.where(ok, nrm, 0.0))
T = sp.csc_matrix((Tv, (Ti, Tj)), shape=(p, p))


def design(loads):
    ii = np.concatenate([rows] * len(chan))
    jj = np.concatenate([off[c] + codes[k] for c, (k, _, _) in enumerate(chan)])
    vv = np.concatenate(loads)
    return sp.csr_matrix((vv, (ii, jj)), shape=(n, p))


Dt = design(load_orth)
S = (Dt.T @ sp.diags(w) @ Dt).tocsc()
# A tiny Tikhonov shift of S itself (1e-10 of its diagonal) makes S and every local block definite, so
# the local solves need no ridge of their own and the null modes are treated alike in S and M.
# A dropped slope (a level whose slope is constant: its orthogonal column is 0) gets 1 on the diagonal.
dS = S.diagonal()
S = (S + sp.diags(np.where(dS > 0, 1e-10 * dS, 1.0))).tocsc()
b = Dt.T @ (w * y)
diagS = S.diagonal()


def cols(c):
    return off[c] + np.arange(chan[c][2])


def sel(idx):
    """P selecting coordinates idx (orthogonal basis)."""
    return sp.csc_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(p, len(idx)))


def subdomains(name):
    out = []
    slope_terms = [k for k in range(nt) if slopes[k] is not None]
    cross = [(a, c) for a in range(len(chan)) for c in range(a + 1, len(chan)) if chan[a][0] != chan[c][0]]
    levels = [sel(np.concatenate([cols(c) for c in range(len(chan)) if chan[c][0] == k])) for k in slope_terms]
    if name in ("main", "both", "combo", "ceiling"):
        out += [sel(np.concatenate([cols(a), cols(c)])) for a, c in cross] + levels
    if name in ("raw", "both"):
        out += [(T @ sel(np.concatenate([cols(a), cols(c)]))).tocsc() for a, c in cross]
        if name == "raw":
            out += levels
    if name in ("combo", "ceiling"):
        for k in slope_terms:
            ci = next(c for c in range(len(chan)) if chan[c] [0] == k and chan[c][1] == "int")
            cs = ci + 1
            L = chan[ci][2]
            others = [c for c in range(len(chan)) if chan[c][0] != k]
            if name == "combo":
                sc = 1.0 / np.sqrt(np.maximum(diagS[cols(ci)], 1e-300))
                for sgn in (1.0, -1.0):
                    comb = sp.csc_matrix(
                        (np.concatenate([sc, sgn * np.ones(L)]),
                         (np.concatenate([cols(ci), cols(cs)]), np.concatenate([np.arange(L)] * 2))),
                        shape=(p, L))
                    for o in others:
                        out.append(sp.hstack([comb, sel(cols(o))]).tocsc())
            else:
                for o in others:
                    out.append(sel(np.concatenate([cols(ci), cols(cs), cols(o)])))
    return out


def precond(Ps):
    facs = []
    for P in Ps:
        A = (P.T @ S @ P).tocsc()
        facs.append((P, spla.splu(A.tocsc(), permc_spec="COLAMD")))

    def apply(r):
        z = np.zeros_like(r)
        for P, f in facs:
            z += P @ f.solve(P.T @ r)
        return z
    return apply


def pcg(apply, tol=1e-8, maxit=5000):
    x = np.zeros(p)
    r = b.copy()
    nb = np.linalg.norm(b)
    z = apply(r)
    q = z.copy()
    rz = r @ z
    for it in range(1, maxit + 1):
        Sq = S @ q
        a = rz / (q @ Sq)
        x += a * q
        r -= a * Sq
        if np.linalg.norm(r) <= tol * nb:
            return it
        if TRACE and it % 250 == 0:
            print(f"    it {it} rel {np.linalg.norm(r) / nb:.2e}", flush=True)
        z = apply(r)
        rz2 = r @ z
        q = z + (rz2 / rz) * q
        rz = rz2
    return f">={maxit}"


print(f"{d.rstrip('/').split('/')[-1]}: n {n}, unknowns {p}, channels {[(k, kd) for k, kd, _ in chan]}", flush=True)
for name in SETS:
    t0 = time.time()
    Ps = subdomains(name)
    M = precond(Ps)
    t1 = time.time()
    its = pcg(M)
    print(f"  {name:8} subdomains {len(Ps):3}  iterations {its!s:>6}  build {t1 - t0:5.1f}s  solve {time.time() - t1:6.1f}s", flush=True)
