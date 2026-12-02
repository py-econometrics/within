"""Random 3FE with fixed level counts (20000 / 5000 / 1000): N grows, so each level gets denser.
python gen_dense.py <N> <outdir>"""

import os
import sys
import numpy as np

n, out = int(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(7)
codes = [rng.integers(0, m, n).astype(np.uint32) for m in (20000, 5000, 1000)]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "meta.txt"), "w") as fh:
    fh.write("3\n1 0\n1 0\n1 0\n")
for k, c in enumerate(codes):
    c.tofile(os.path.join(out, f"t{k}.u32"))
y = sum(np.sin(c * (k + 1.0)) for k, c in enumerate(codes)) + rng.standard_normal(n)
y.tofile(os.path.join(out, "resp.f64"))
print(out, n)
