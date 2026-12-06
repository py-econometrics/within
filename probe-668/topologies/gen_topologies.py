"""#668 topology set: AKM panels with slopes from a 2^(11-6) resolution-IV fractional factorial.

    python gen_topologies.py design                      print both fractions (tuning, holdout)
    python gen_topologies.py gen <id> <n_obs> <outdir>   write panel <id> (t00..t31, h00..h31)

Factors, low / high:
    A mobility            0.001 / 0.05        (move probability per worker-year)
    B sorting             1 / 1e4             (assortative matching strength)
    C size_tail           2.0 / 0.9           (Pareto tail of firm sizes: thin / heavy)
    D communities         5 ind., 80 % own / 50 ind., 99 % own   (industries, own-industry share)
    E n_years             5 / 20
    F workers per firm    2 / 20
    G unbalanced          no / yes            (random entry and exit, about 30 % of worker-years cut)
    H slope placement     worker and firm / firm only
    J weights             none / 10^U(-1,1)
    K, L slope spec       (-,-) near-shared year, eps 1e-3   (+,-) near-shared year, eps 1e-7
                          (-,+) experience / tenure          (+,+) independent, Student-t(3)

Tuning fraction: generators F=ABC G=BCD H=CDE J=ACD K=ADE L=BDE, seed 42. Holdout fraction: the
same with L=-BDE (the complementary half of the 2^(11-5)), seed 43, so no holdout panel repeats a
tuning panel's factor combination. Graph from benchmarks._problems.AssortativeMobility, a year
fixed effect as the third term, response as benchmarks.suites.akm_slopes._slope_case, written in
the patch spike's format (meta.txt, t{k}.u32, t{k}.slope.f64, resp.f64, weights.f64).
"""

import itertools
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, "/Users/kristof/Projects/within")

from benchmarks._problems import AssortativeMobility, _make_response, _reindex  # noqa: E402

FACTORS = "ABCDEFGHJKL"
BASE = "ABCDE"
GENS = {"F": "ABC", "G": "BCD", "H": "CDE", "J": "ACD", "K": "ADE", "L": "BDE"}


def fraction(holdout: bool) -> list[dict[str, int]]:
    rows = []
    for signs in itertools.product((-1, 1), repeat=len(BASE)):
        r = dict(zip(BASE, signs))
        for f, word in GENS.items():
            r[f] = int(np.prod([r[c] for c in word]))
        if holdout:
            r["L"] = -r["L"]
        rows.append(r)
    return rows


def resolution() -> int:
    """Shortest word in the defining relation (the subgroup the generator words span)."""
    words = [frozenset(w + f) for f, w in GENS.items()]
    best = 99
    for k in range(1, len(words) + 1):
        for combo in itertools.combinations(words, k):
            w = frozenset()
            for x in combo:
                w = w ^ x
            best = min(best, len(w))
    return best


def params(r: dict[str, int]) -> dict:
    hi = lambda f: r[f] > 0  # noqa: E731
    spec = {(False, False): "near_shared_1e-3", (True, False): "near_shared_1e-7",
            (False, True): "experience_tenure", (True, True): "independent_t3"}[(hi("K"), hi("L"))]
    return dict(
        mobility=0.05 if hi("A") else 0.001,
        sorting=1e4 if hi("B") else 1.0,
        size_tail=0.9 if hi("C") else 2.0,
        n_industries=50 if hi("D") else 5,
        own_industry_share=0.99 if hi("D") else 0.8,
        n_years=20 if hi("E") else 5,
        workers_per_firm=20 if hi("F") else 2,
        unbalanced=hi("G"),
        placement="firm" if hi("H") else "both",
        weights=hi("J"),
        spec=spec,
    )


def panel_id(holdout: bool, i: int) -> str:
    return f"{'h' if holdout else 't'}{i:02d}"


def lookup(pid: str) -> tuple[dict, int]:
    holdout = pid[0] == "h"
    return params(fraction(holdout)[int(pid[1:])]), 43 if holdout else 42


def generate(p: dict, n_obs: int, seed: int, out: str) -> None:
    rng = np.random.default_rng(seed)
    T = p["n_years"]
    cut = max(1, round(T * 0.3)) if p["unbalanced"] else 0
    keep_share = 1.0 - cut / T  # entry and exit each drop U{0..cut} years: cut/2 on average
    n_workers = max(2, int(n_obs / (T * keep_share)))
    design = replace(
        AssortativeMobility(),
        n_workers=n_workers,
        n_firms=max(2, n_workers // p["workers_per_firm"]),
        n_years=T,
        n_industries=p["n_industries"],
        own_industry_share=p["own_industry_share"],
        size_tail=p["size_tail"],
        sorting=p["sorting"],
        mobility=p["mobility"],
    )
    paths = design.simulate(rng)  # (n_workers, T)

    # entry and exit: each worker is observed on one contiguous spell
    if p["unbalanced"]:
        entry = rng.integers(0, cut + 1, size=n_workers)
        exit_ = T - 1 - rng.integers(0, cut + 1, size=n_workers)
        exit_ = np.maximum(exit_, np.minimum(entry + 1, T - 1))
    else:
        entry = np.zeros(n_workers, dtype=np.int64)
        exit_ = np.full(n_workers, T - 1)
    years = np.arange(T)
    seen = (years[None, :] >= entry[:, None]) & (years[None, :] <= exit_[:, None])

    # tenure: years at the current firm, counted over observed years; experience: cohort + year
    tenure = np.zeros((n_workers, T))
    for t in range(1, T):
        stayed = (paths[:, t] == paths[:, t - 1]) & seen[:, t - 1]
        tenure[:, t] = (tenure[:, t - 1] + 1.0) * stayed
    cohort = rng.integers(0, 30, size=n_workers)

    wi, ti = np.nonzero(seen)
    codes = [_reindex(ids).astype(np.uint32) for ids in (wi, paths[wi, ti], ti)]
    n_levels = [int(c.max()) + 1 for c in codes]
    year = ti.astype(np.float64)
    experience = (cohort[wi] + ti).astype(np.float64)
    ten = tenure[wi, ti]
    n = len(year)

    srng = np.random.default_rng(seed + 1000)
    y = _make_response(codes, n_levels, srng)
    spec = p["spec"]
    if spec.startswith("near_shared"):
        eps = float(spec.split("_")[-1])
        ws, fs = year, year + eps * srng.standard_normal(n)
    elif spec == "experience_tenure":
        ws, fs = experience, ten
    else:
        ws, fs = srng.standard_t(3, size=n), srng.standard_t(3, size=n)
    if p["placement"] == "firm":
        ws = None
    for factor, z in ((0, ws), (1, fs)):
        if z is not None:
            gamma = 0.5 * srng.standard_normal(n_levels[factor])
            y = y + z * gamma[codes[factor]]

    os.makedirs(out, exist_ok=True)
    terms = [(codes[0], ws), (codes[1], fs), (codes[2], None)]
    with open(os.path.join(out, "meta.txt"), "w") as fh:
        fh.write(f"{len(terms)}\n")
        for k, (c, z) in enumerate(terms):
            c.astype("<u4").tofile(os.path.join(out, f"t{k}.u32"))
            if z is not None:
                np.asarray(z, dtype="<f8").tofile(os.path.join(out, f"t{k}.slope.f64"))
            fh.write(f"1 {int(z is not None)}\n")
    np.asarray(y, dtype="<f8").tofile(os.path.join(out, "resp.f64"))
    if p["weights"]:
        w = 10.0 ** np.random.default_rng(seed + 2000).uniform(-1.0, 1.0, size=n)
        w.astype("<f8").tofile(os.path.join(out, "weights.f64"))
    with open(os.path.join(out, "params.txt"), "w") as fh:
        fh.write(f"{p}\nseed {seed} n_obs {n} levels {n_levels}\n")
    print(out, n, n_levels, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "design":
        print(f"resolution {resolution()}")
        for holdout in (False, True):
            for i, r in enumerate(fraction(holdout)):
                print(panel_id(holdout, i), "".join("+" if r[f] > 0 else "-" for f in FACTORS), params(r))
    else:
        p, seed = lookup(sys.argv[2])
        generate(p, int(sys.argv[3]), seed, sys.argv[4])
