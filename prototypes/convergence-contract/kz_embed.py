"""Numerical check of the Kyng–Zhang embedding into within's two-factor slope designs.

A 2-commodity incidence B (Kyng–Zhang Def. 1.2): rows sqrt(w) s^T (x_i - x_j), s in {(1,0), (0,1), (1,1)}.
Within's design: each observation e joins one worker i and one firm f; its row is
u_e^T theta_i + u_e^T phi_f (two-sided slopes) or u_e^T theta_i + phi_f (firm intercept only),
with u_e = (1, z_e) and observation weight w_e.

Checks, on random instances:
  1. two-sided, subdivided: the least-squares problem in (theta, phi) with phi eliminated equals
     the 2-commodity least-squares problem in x = M theta-coordinates (matrix and right-hand side);
  2. one-sided: the same with one two-observation firm per 2-commodity edge.
"""

import numpy as np

rng = np.random.default_rng(0)
DIRS = {0: np.array([1.0, 0.0]), 1: np.array([0.0, 1.0]), 2: np.array([1.0, 1.0])}
ZS = {0: 0.0, 1: 2.0, 2: 1.0}  # z for each direction under the change of basis below
# M^T u_z ∝ s: u_0=(1,0) -> e1, u_2=(1,2) -> e2, u_1=(1,1) -> (e1+e2)/2. Columns of M^{-T}... solve:
U = np.array([[1.0, 0.0], [1.0, 2.0]])  # rows u_{z=0}, u_{z=2}
T = np.linalg.solve(
    U, np.eye(2)
)  # T with u_z^T T = target rows: (1,0) for z=0, (0,1) for z=2
SCALE = {
    0: 1.0,
    1: 1.0,
    2: 2.0,
}  # u_{z=1}^T T = (1/2, 1/2): direction (1,1) at scale 1/2

n_v, n_e = 7, 18
edges = []
for _ in range(n_e):
    i, j = rng.choice(n_v, 2, replace=False)
    edges.append(
        (i, j, int(rng.integers(3)), rng.uniform(0.5, 3.0), rng.standard_normal())
    )

# The 2-commodity system: rows sqrt(w) s^T (x_i - x_j) = sqrt(w) d.
B = np.zeros((n_e, 2 * n_v))
d = np.zeros(n_e)
for r, (i, j, s, w, rhs) in enumerate(edges):
    B[r, 2 * i : 2 * i + 2] = np.sqrt(w) * DIRS[s]
    B[r, 2 * j : 2 * j + 2] = -np.sqrt(w) * DIRS[s]
    d[r] = np.sqrt(w) * rhs
L_kz, b_kz = B.T @ B, B.T @ d


def schur_ls(D, y, wts, keep):
    """Normal matrix and rhs of min ||W^1/2 (y - D x)|| after eliminating the columns not in keep."""
    W = np.diag(wts)
    G, g = D.T @ W @ D, D.T @ W @ y
    drop = np.setdiff1d(np.arange(D.shape[1]), keep)
    Gdd_p = np.linalg.pinv(G[np.ix_(drop, drop)])
    S = G[np.ix_(keep, keep)] - G[np.ix_(keep, drop)] @ Gdd_p @ G[np.ix_(drop, keep)]
    s = g[keep] - G[np.ix_(keep, drop)] @ Gdd_p @ g[drop]
    return S, s


def to_x(S, s):
    """theta = T x per vertex: transform the theta-system into x coordinates."""
    Tb = np.kron(np.eye(n_v), T)
    return Tb.T @ S @ Tb, Tb.T @ s


# 1. Two-sided slopes, subdivided: worker = original vertex, firm k = edge's midpoint (phi = -x_k).
rows, y, wts = [], [], []
for k, (i, j, s, w, rhs) in enumerate(edges):
    z = ZS[s]
    u = np.array([1.0, z])
    for v, sign in ((i, 1.0), (j, -1.0)):
        row = np.zeros(2 * n_v + 2 * n_e)
        row[2 * v : 2 * v + 2] = sign * u
        row[2 * n_v + 2 * k : 2 * n_v + 2 * k + 2] = (
            sign * u
        )  # phi_k = -x_k on the i side ...
        rows.append(row)
        # u^T theta_i + u^T phi_k with phi_k = -x_k: residual of s^T(x_i - x_k) - a; the j side flips.
        y.append(rhs / (2 * SCALE[s]))
        wts.append(2.0 * w * SCALE[s] ** 2)
D = np.array(rows)
S, s_rhs = schur_ls(D, np.array(y), np.array(wts), np.arange(2 * n_v))
Sx, sx = to_x(S, s_rhs)
print(
    "two-sided, subdivided: |S - L| / |L| =",
    np.linalg.norm(Sx - L_kz) / np.linalg.norm(L_kz),
)
print(
    "                       |s - b| / |b| =",
    np.linalg.norm(sx - b_kz) / np.linalg.norm(b_kz),
)

# 2. One-sided slopes: workers (1, z), firms intercept only; one firm with two observations per edge.
rows, y, wts = [], [], []
for k, (i, j, s, w, rhs) in enumerate(edges):
    u = np.array([1.0, ZS[s]])
    for v, yy in ((i, rhs / SCALE[s]), (j, 0.0)):
        row = np.zeros(2 * n_v + n_e)
        row[2 * v : 2 * v + 2] = u
        row[2 * n_v + k] = 1.0
        rows.append(row)
        y.append(yy)
        wts.append(2.0 * w * SCALE[s] ** 2)
D = np.array(rows)
S, s_rhs = schur_ls(D, np.array(y), np.array(wts), np.arange(2 * n_v))
Sx, sx = to_x(S, s_rhs)
print(
    "one-sided, firm gadget: |S - L| / |L| =",
    np.linalg.norm(Sx - L_kz) / np.linalg.norm(L_kz),
)
print(
    "                        |s - b| / |b| =",
    np.linalg.norm(sx - b_kz) / np.linalg.norm(b_kz),
)
