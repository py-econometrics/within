# ruff: noqa
"""One solve; prints the probe build lines (blocks, vertices, steps, phases) and RSS after construct / solve."""

import os, sys, resource, tempfile, numpy as np, within as w

rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
d = np.load(sys.argv[1])
n_terms = sum(k.startswith("codes_") for k in d.files)
eff = [
    w.Effect(
        d[f"codes_{i}"],
        True,
        [d[k] for k in sorted(d.files) if k.startswith(f"slopes_{i}_")] or None,
    )
    for i in range(n_terms)
]
y = d["y"]
wts = d["w"] if "w" in d.files else None
r0 = rss()
errf = tempfile.TemporaryFile(mode="w+b")
saved = os.dup(2)
os.dup2(errf.fileno(), 2)
s = w.Solver(eff, wts, w.PreconditionerConfig.Adaptive(), threads=8)
r1 = rss()
res = s.solve(y, w.LsmrOptions(tol=1e-8, maxiter=20000), threads=8)
r2 = rss()
os.dup2(saved, 2)
errf.seek(0)
lines = errf.read().decode(errors="replace").splitlines()
print(f"loaded {r0:.0f} construct {r1:.0f} end {r2:.0f} MB  it {res.iterations}")
for ln in lines:
    if ln.startswith(("[probe-schwarz]", "[probe-build]", "[probe-block]")):
        print(" ", ln)
