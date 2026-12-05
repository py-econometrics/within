"""Algebraic GenEO for the reduced normal equations (Al Daas, Jolivet & Scott 2022, Spillane et al. 2014).

python geneo.py <n_obs> <mobility> <spec>   env PARTS (firms per subdomain, 48), TAUS (0.1), ONE (as,m1), POU (mult|bool),
                                            SEED, EPS, BENCH, MAXIT, SOLVER
- Subdomains Ω_i: METIS parts of the firm graph (any S coupling); overlap Ω̃_i = Ω_i ∪ its graph neighbours.
- Local Neumann matrix C̃_i = Σ_{workers touching Ω_i} S_w restricted to Ω̃_i (data space: (I−P_w) D_k rows).
- Dirichlet C_ii = S restricted to Ω̃_i; PoU D_i (1/multiplicity, or 1 on Ω_i and 0 on the overlap).
- Coarse space: R_iᵀ D_i v for C̃_i v = μ D_i C_ii D_i v with μ < τ; plus the years. Balanced two-level map.
- One level: ONE=as is additive Schwarz Σ R_iᵀ C_ii⁺ R_i (+ the year diagonal); ONE=m1 is within's map with level domains.
"""

import os
import sys

os.environ.setdefault("GAUGE", "0")
os.environ.setdefault("CONDENSE", "0")
SRC = "/private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/sparse7.py"
lines = open(SRC).read().splitlines()
cut = next(i for i, l in enumerate(lines) if l.startswith("for theta in THETA"))
exec(compile("\n".join(lines[:cut]), "sparse7_head", "exec"))

import pymetis  # noqa: E402

t0 = time.time()
PARTS = int(os.environ.get("PARTS", "48"))
POU = os.environ.get("POU", "mult")
Fa = Fs.copy().tocsr()
Fa.data[:] = 1.0
Fa.setdiag(0)
Fa.eliminate_zeros()
deg = np.diff(Fa.indptr)
HUB = float(os.environ.get("HUB", "8"))
hub = deg > HUB * max(deg[deg > 0].mean(), 1) if HUB > 0 else np.zeros(nf, bool)
keepf = ~hub
Fk = Fa[keepf][:, keepf].tocsr()
nparts = max(2, int(np.ceil(keepf.sum() / PARTS)))
_, mk = pymetis.part_graph(nparts, xadj=Fk.indptr, adjncy=Fk.indices)
memb = np.full(nf, -1)
memb[np.flatnonzero(keepf)] = np.asarray(mk)
t_part = time.time() - t0

# firm -> rows, worker -> rows
f_order = np.argsort(f, kind="stable")
f_ptr = np.r_[0, np.cumsum(np.bincount(f, minlength=nf))]
w_order = np.argsort(w, kind="stable")
w_ptr = np.r_[0, np.cumsum(np.bincount(w, minlength=nw))]
Dk_csr, De_csr = Dk.tocsr(), De.tocsr()

subs = []
for i in range(nparts):
    core = np.flatnonzero(memb == i)
    if len(core) == 0:
        continue
    nb = np.unique(
        np.concatenate([Fa.indices[Fa.indptr[x] : Fa.indptr[x + 1]] for x in core])
    )
    nb = nb[~hub[nb]]
    ext = np.union1d(core, nb)
    subs.append((core, ext))
mult = np.zeros(nf)
for core, ext in subs:
    mult[ext] += 1


def neumann(core, ix):
    """Σ over workers touching the core of S_w restricted to ix, in data space."""
    rows_c = np.concatenate([f_order[f_ptr[x] : f_ptr[x + 1]] for x in core])
    ws = np.unique(w[rows_c])
    rows = np.concatenate([w_order[w_ptr[q] : w_ptr[q + 1]] for q in ws])
    X = Dk_csr[rows][:, ix].toarray()
    E = De_csr[rows][:, np.r_[2 * ws, 2 * ws + 1]].toarray()
    di = dinv[np.r_[2 * ws, 2 * ws + 1]]
    X = X - E @ (di[:, None] * (E.T @ X))
    return X.T @ X


TAUS_G = [float(t) for t in os.environ.get("TAUS", "0.1").split(",")]
DEDUP = os.environ.get("DEDUP", "1") == "1"
sub_of_firm = {}
kept = {}  # (tau, subdomain) -> (rows, dense cols) of kept columns
n_dup = {t: 0 for t in TAUS_G}
cols = {t: [] for t in TAUS_G}
as_r, as_c, as_v = [], [], []
sizes = []
t1 = time.time()
for si, (core, ext) in enumerate(subs):
    idx = np.r_[ext, nf + ext]
    ix = idx[live[idx]]
    if len(ix) == 0:
        continue
    sizes.append(len(ext))
    Cii = S[ix][:, ix].toarray()
    Cii = (Cii + Cii.T) / 2
    Ct = neumann(core, ix)
    Ct = (Ct + Ct.T) / 2
    firm_of = ix % nf
    if POU == "bool":
        Dw = np.isin(firm_of, core).astype(float)
    else:
        Dw = 1.0 / mult[firm_of]
    if os.environ.get("ONE", "as") == "pairs":
        # region × channel-pair pieces (Dirichlet cuts of within's pair operators, exact pinv standing in for
        # approx-chol), two-sided PoU 1/√(3·mult + 1); M_i = the region's pieces + its firms' level blocks
        dpou = 1.0 / np.sqrt(3.0 * mult[firm_of] + 1.0)
        Mi = np.zeros((len(ix), len(ix)))
        for off, A in fpairs:
            sel = np.flatnonzero((ix >= off) & (ix < off + nf))
            if len(sel) == 0:
                continue
            g = ix[sel] - off
            Al = A[g][:, g].toarray()
            Al = (Al + Al.T) / 2
            ev, U = np.linalg.eigh(Al)
            okp = ev > 1e-12 * max(ev.max(), 1e-300)
            P = (
                dpou[sel][:, None]
                * ((U[:, okp] / ev[okp]) @ U[:, okp].T)
                * dpou[sel][None, :]
            )
            Mi[np.ix_(sel, sel)] += P
            as_r.append(np.repeat(ix[sel], len(sel)))
            as_c.append(np.tile(ix[sel], len(sel)))
            as_v.append(P.ravel())
        posx = {int(j): a for a, j in enumerate(ix)}
        for x in ext:
            li = [(posx[j], j // nf) for j in (int(x), nf + int(x)) if j in posx]
            for a, ca in li:
                for b_, cb in li:
                    Mi[a, b_] += lb[x, ca, cb] / (3.0 * mult[x] + 1.0)
        lam, Q = np.linalg.eigh((Mi + Mi.T) / 2)
        ok = lam > 1e-12 * lam.max()
        W = Q[:, ok] * np.sqrt(lam[ok])  # vᵀ C̃ v against vᵀ M_i⁻¹ v
        Dw = np.ones(len(ix))
    else:
        B = Dw[:, None] * Cii * Dw[None, :]
        lam, Q = np.linalg.eigh(B)
        ok = lam > 1e-12 * lam.max()
        W = Q[:, ok] / np.sqrt(lam[ok])
    Hm = W.T @ Ct @ W
    Hm = (Hm + Hm.T) / 2
    try:
        mu, Y = np.linalg.eigh(Hm)
    except np.linalg.LinAlgError:
        import scipy.linalg as sla

        print(
            f"      eigh fallback: size {Hm.shape[0]}, finite {np.isfinite(Hm).all()}, max {np.abs(Hm).max():.1e}",
            flush=True,
        )
        mu, Y = sla.eigh(Hm, driver="evr")
    V = W @ Y
    nbr_subs = sorted({q for x in ext for q in sub_of_firm.get(int(x), ())})
    for x in ext:
        sub_of_firm.setdefault(int(x), []).append(si)
    for t in TAUS_G:
        sel = np.flatnonzero(mu < t)
        if len(sel) == 0:
            continue
        Zl = Dw[:, None] * V[:, sel]
        Zl /= np.linalg.norm(Zl, axis=0)
        if DEDUP:
            # own columns first: S-orthonormal basis, drop local null/duplicate directions
            G = Zl.T @ Cii @ Zl
            ev, U = np.linalg.eigh((G + G.T) / 2)
            dZ = (Zl * Zl).T @ np.diag(Cii)
            okl = ev > 1e-10 * max(ev.max(), 1e-300)
            Zl = Zl @ U[:, okl]
            Zl /= np.linalg.norm(Zl, axis=0)
            # against overlapping subdomains' kept columns
            prev = [kept[(t, q)] for q in nbr_subs if (t, q) in kept]
            if prev:
                rows_p = np.unique(np.concatenate([r for r, _ in prev]))
                pos = {j: a for a, j in enumerate(rows_p)}
                Zp = np.zeros((len(rows_p), sum(c.shape[1] for _, c in prev)))
                o = 0
                for r, c in prev:
                    Zp[[pos[j] for j in r], o : o + c.shape[1]] = c
                    o += c.shape[1]
                SZl = S[:, ix] @ Zl
                SZl_p = SZl[rows_p]
                Gp = Zp.T @ (S[rows_p][:, rows_p] @ Zp)
                evp, Up = np.linalg.eigh((Gp + Gp.T) / 2)
                okp = evp > 1e-10 * max(evp.max(), 1e-300)
                Gpi = (Up[:, okp] / evp[okp]) @ Up[:, okp].T
                Bm = Zp.T @ SZl_p
                Ez = np.einsum("ij,ij->j", Zl, SZl[ix])
                res = Ez - np.einsum("ij,ij->j", Bm, Gpi @ Bm)
                keepc_ = res > 1e-6 * Ez
                n_dup[t] += int((~keepc_).sum())
                Zl = Zl[:, keepc_]
            kept[(t, si)] = (ix, Zl)
        for k in range(Zl.shape[1]):
            cols[t].append((ix, Zl[:, k]))
    if os.environ.get("ONE", "as") == "as":
        ev, U = np.linalg.eigh(Cii)
        okc = ev > 1e-12 * ev.max()
        Ci = (U[:, okc] / ev[okc]) @ U[:, okc].T
        as_r.append(np.repeat(ix, len(ix)))
        as_c.append(np.tile(ix, len(ix)))
        as_v.append(Ci.ravel())
t_loc = time.time() - t1
sz = np.array(sizes)
print(
    f"    GenEO: {len(subs)} subdomains (core ≈{PARTS} firms), overlapped firms mean {sz.mean():.0f} max {sz.max()}; "
    f"multiplicity mean {mult[mult > 0].mean():.2f} max {int(mult.max())}; partition {t_part:.2f}s, local {t_loc:.2f}s",
    flush=True,
)

if os.environ.get("ONE", "as") == "pairs":
    MAS = sp.csr_matrix(
        (np.concatenate(as_v), (np.concatenate(as_r), np.concatenate(as_c))),
        shape=(n, n),
    )
    lw = 1.0 / (3.0 * mult + 1.0)

    def M0(x):
        x = np.where(live, x, 0.0)
        out = MAS @ x
        xi, xs = x[:nf], x[nf : 2 * nf]
        out[:nf] += lw * (lb[:, 0, 0] * xi + lb[:, 0, 1] * xs)
        out[nf : 2 * nf] += lw * (lb[:, 1, 0] * xi + lb[:, 1, 1] * xs)
        out[2 * nf :] += yb * x[2 * nf :]
        return np.where(live, out, 0.0)

    one = "region × pair cover"
elif os.environ.get("ONE", "as") == "as":
    MAS = sp.csr_matrix(
        (np.concatenate(as_v), (np.concatenate(as_r), np.concatenate(as_c))),
        shape=(n, n),
    )

    def M0(x):
        x = np.where(live, x, 0.0)
        out = MAS @ x
        out[2 * nf :] += yb * x[2 * nf :]
        return np.where(live, out, 0.0)

    one = "AS(GenEO subdomains)"
else:
    M0 = M1
    one = "within M1"

hd = np.r_[np.flatnonzero(hub), nf + np.flatnonzero(hub)]
hd = hd[live[hd]]
Zh = sp.csc_matrix((np.ones(len(hd)), (hd, np.arange(len(hd)))), shape=(n, len(hd)))
print(
    f"    hubs (degree > {HUB:g}× mean): {int(hub.sum())} firms, {len(hd)} dofs; duplicates dropped: {n_dup}",
    flush=True,
)
Zy = sp.hstack([Zy, Zh]).tocsc()
for t in TAUS_G:
    cl = cols[t]
    rows_ = np.concatenate([a for a, _ in cl]) if cl else np.zeros(0, int)
    vals_ = np.concatenate([v for _, v in cl]) if cl else np.zeros(0)
    cid = (
        np.concatenate([np.full(len(a), q) for q, (a, _) in enumerate(cl)])
        if cl
        else np.zeros(0, int)
    )
    Zg = sp.csc_matrix((vals_, (rows_, cid)), shape=(n, len(cl)))
    Mb, k = balanced(M0, sp.hstack([Zg, Zy]).tocsc())
    report(
        f"GenEO τ={t:g} one={os.environ.get('ONE', 'as')}",
        Mb,
        k,
        f"  local cols {len(cl)}, build {t_part + t_loc:.2f}s",
    )
