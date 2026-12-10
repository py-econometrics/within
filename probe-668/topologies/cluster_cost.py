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
import scipy.sparse as sp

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


# Cost-only probe of the non-overlapping cluster windows (PART levels each, COMBINE=seq):
# no dense M, no main subdomains. Reports what grows with n.
PART = int(os.environ.get("PART", "16"))
lvl_terms = [
    k for k in range(nt) if k != e and sum(1 for c in kc if chan[c][0] == k) > 1
]
node = np.full(S.shape[0], -1, dtype=np.int64)
base, nn = {}, 0
for t in lvl_terms:
    base[t] = nn
    nn += chan[next(c for c in kc if chan[c][0] == t)][2]
for i, c in enumerate(kc):
    if chan[c][0] in lvl_terms:
        node[kcols(i)] = base[chan[c][0]] + np.arange(chan[c][2])
dS_ = S.diagonal()
isd = np.where(dS_ > 0, 1.0 / np.sqrt(np.where(dS_ > 0, dS_, 1.0)), 0.0)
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
t0 = time.time()
cl = -np.ones(nn, dtype=np.int64)
ncl = 0
wins = []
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
        wins.append(idx)
    ncl += 1
t_part = time.time() - t0
Sl = S[live][:, live].tocsc()
t0 = time.time()
work = inv = store = 0
sizes = np.array([len(g) for g in wins])
wid = -np.ones(p, dtype=np.int64)
for j, g in enumerate(wins):
    gl = pos[g]
    wid[gl] = j
    rows_ = np.unique(Sl[:, gl].indices)
    blk = Sl[gl][:, gl].toarray()
    lam, Q = np.linalg.eigh(blk)
    work += len(gl) * len(rows_)
    inv += len(gl) ** 2
t_setup = time.time() - t0
# Colouring: windows adjacent when S couples them (the multiplicative sweep's dependency graph).
Lc = Sl.tocoo()
mm = (wid[Lc.row] >= 0) & (wid[Lc.col] >= 0) & (wid[Lc.row] != wid[Lc.col])
W = sp.csr_matrix(
    (np.ones(mm.sum()), (wid[Lc.row[mm]], wid[Lc.col[mm]])),
    shape=(len(wins), len(wins)),
)
W.sum_duplicates()
deg = np.diff(W.indptr)
col = -np.ones(len(wins), dtype=np.int64)
for v in np.argsort(-deg, kind="stable"):
    used = set(col[W.indices[W.indptr[v] : W.indptr[v + 1]]].tolist())
    c = 0
    while c in used:
        c += 1
    col[v] = c
ncol = int(col.max()) + 1
csz = np.bincount(col)
covered = (wid >= 0).mean()
print(
    f"RESULT {d.rstrip('/').split('/')[-1]} n={n} live={p} levels={nn} nnzS/obs={Sl.nnz / n:.2f} "
    f"windows={len(wins)} DOFs mean={sizes.mean():.1f} max={sizes.max()} covered={covered:.2f} "
    f"pass/nnzS={work / Sl.nnz:.2f} inv/nnzS={inv / Sl.nnz:.2f} inv/obs={inv / n:.2f} "
    f"win_deg max={deg.max()} mean={deg.mean():.1f} colours={ncol} largest_colour={csz.max()} smallest={csz.min()} "
    f"t_partition={t_part:.1f}s t_blocks={t_setup:.1f}s t_total={time.time() - T0:.1f}s",
    flush=True,
)
