"""Generate every case once, so both versions solve identical inputs."""

import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import problems as P

OUT = sys.argv[2]


def save(name, cats, y, slopes=None, weights=None, shuffle=False, batch=0):
    cats = [np.asarray(c, dtype=np.int64) for c in cats]
    n = len(y)
    if shuffle:
        p = np.random.default_rng(7).permutation(n)
        cats = [c[p] for c in cats]
        y = y[p]
        if slopes is not None:
            slopes = {k: [z[p] for z in v] for k, v in slopes.items()}
    # compact labels so both versions see the same zero-based codes
    codes = np.stack(
        [np.unique(c, return_inverse=True)[1].astype(np.uint32) for c in cats], axis=1
    )
    d = {"codes": codes, "y": np.ascontiguousarray(y, dtype=np.float64)}
    if weights is not None:
        d["weights"] = weights
    if batch:
        rng = np.random.default_rng(11)
        d["Y"] = np.column_stack(
            [y] + [y + rng.standard_normal(n) for _ in range(batch - 1)]
        )
    if slopes:
        for k, v in slopes.items():
            for j, z in enumerate(v):
                d[f"slope_{k}_{j}"] = z
    np.savez(f"{OUT}/{name}.npz", **d)
    print(
        name, n, [int(codes[:, j].max()) + 1 for j in range(codes.shape[1])], flush=True
    )


def gen(key, **kw):
    cats, _, y = P.get_generator(key)(**kw)
    return cats, y


def with_slopes(cats, y, term, k, seed):
    rng = np.random.default_rng(seed)
    lv = np.unique(cats[term], return_inverse=True)[1]
    zs = []
    for _ in range(k):
        z = rng.standard_normal(len(y))
        y = y + z * (0.5 * rng.standard_normal(lv.max() + 1))[lv]
        zs.append(z)
    return y, {term: zs}


large = len(sys.argv) < 4 or sys.argv[3] != "small"
if large:
    N = 2_000_000
    c, y = gen("fixest_dgp", n_obs=N, dgp_type="simple", n_fe=2)
    save("L_fixest_simple_2fe", c, y)
    c, y = gen("fixest_dgp", n_obs=N, dgp_type="simple", n_fe=3)
    save("L_fixest_simple_3fe", c, y)
    c, y = gen("fixest_dgp", n_obs=N, dgp_type="difficult", n_fe=3)
    save("L_fixest_difficult_3fe", c, y)
    save("L_fixest_difficult_3fe_shuffled", c, y, shuffle=True)
    w = np.random.default_rng(3).uniform(0.2, 5.0, N)
    save("L_fixest_difficult_3fe_weighted", c, y, weights=w)
    save("L_fixest_difficult_3fe_batch4", c, y, batch=4)
    akm = {"n_workers": 300_000, "n_firms": 15_000}
    c, y = gen("akm_realistic", **akm)
    save("L_akm_realistic_3fe", c, y)
    save("L_akm_realistic_3fe_shuffled", c, y, shuffle=True)
    save(
        "L_akm_realistic_3fe_weighted",
        c,
        y,
        weights=np.random.default_rng(4).uniform(0.2, 5.0, len(y)),
    )
    c, y = gen("akm_realistic", n_fe=2, **akm)
    save("L_akm_realistic_2fe", c, y)
    c, y = gen("akm_low_mobility", **akm)
    save("L_akm_low_mobility_3fe", c, y)
    c, y = gen("akm_power_law", **akm)
    save("L_akm_power_law_3fe", c, y)
    c, y = gen("akm_disconnected", **akm)
    save("L_akm_disconnected_3fe", c, y)
    c, y = gen("random_kfe", k=5, n_rows=1_000_000)
    save("L_random_5fe", c, y)
    c, y = gen("hub_kfe", k=3, n_rows=1_000_000)
    save("L_hub_3fe", c, y)
    c, y = gen("dominant_block_kfe", k=3, n_rows=1_000_000)
    save("L_dominant_block_3fe", c, y)
    c, y = gen("imbalanced_kfe", k=4, n_rows=1_000_000)
    save("L_imbalanced_4fe", c, y)
    for dgp in ("simple", "difficult"):
        c, y = gen("fixest_dgp", n_obs=1_000_000, dgp_type=dgp, n_fe=3)
        for k in (1, 3):
            y2, s = with_slopes(c, y, 0, k, 5)
            save(f"L_slopes_{dgp}_worker{k}", c, y2, slopes=s)
        y2, s = with_slopes(c, y, 2, 1, 6)
        save(f"L_slopes_{dgp}_firm1", c, y2, slopes=s)
    c, y = gen("akm_realistic", **akm)
    y2, s = with_slopes(c, y, 0, 2, 8)
    save("L_slopes_akm_worker2", c, y2, slopes=s)
else:
    for key in [
        "sparse_3fe",
        "chain_3fe",
        "barbell_3fe",
        "imbalanced_3fe",
        "clustered_3fe",
        "chain_2fe",
        "star_2fe",
        "barbell_2fe",
        "expander_2fe",
        "grid_2fe",
        "sparse_kfe",
        "chain_kfe",
        "akm_power_law",
        "akm_low_mobility",
        "akm_disconnected",
        "akm_realistic",
        "random_kfe",
        "hub_kfe",
        "dominant_block_kfe",
        "imbalanced_kfe",
        "disconnected_kfe",
        "uniform_kfe",
    ]:
        c, y = gen(key)
        save(f"S_{key}", c, y)
    c, y = gen("fixest_dgp", n_obs=100_000, dgp_type="difficult", n_fe=3)
    save("S_fixest_difficult_3fe", c, y)
    y2, s = with_slopes(c, y, 0, 2, 9)
    save("S_slopes_difficult_worker2", c, y2, slopes=s)
    c, y = gen("akm_realistic")
    y2, s = with_slopes(c, y, 1, 1, 10)
    save("S_slopes_akm_year1", c, y2, slopes=s)
