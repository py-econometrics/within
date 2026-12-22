"""Convert hard_cases.py panels to the patch spike's generic format, one directory per column.

python hard_to_spike.py <hard_cases.py out dir> <spike panel dir>
Skips the "-perm" twins. Terms: worker (intercept + wslope0 if any), firm (intercept + fslope0
if any), year (intercept). Copies weights.f64 when the case has one.
"""

import os
import shutil
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
for case in sorted(os.listdir(src)):
    d = os.path.join(src, case)
    if case.endswith("-perm") or not os.path.isdir(d):
        continue
    codes = [np.fromfile(os.path.join(d, f"codes{i}.u32"), np.uint32) for i in range(3)]
    n = len(codes[0])
    slopes = [os.path.join(d, f) for f in ("wslope0.f64", "fslope0.f64")]
    ys = np.fromfile(os.path.join(d, "ys.f64"), np.float64).reshape(-1, n)
    for j, y in enumerate(ys):
        out = os.path.join(dst, f"{case}_c{j}")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "meta.txt"), "w") as fh:
            fh.write("3\n")
            for k in range(3):
                has = k < 2 and os.path.exists(slopes[k])
                codes[k].tofile(os.path.join(out, f"t{k}.u32"))
                if has:
                    shutil.copy(slopes[k], os.path.join(out, f"t{k}.slope.f64"))
                fh.write(f"1 {int(has)}\n")
        y.tofile(os.path.join(out, "resp.f64"))
        if os.path.exists(os.path.join(d, "weights.f64")):
            shutil.copy(
                os.path.join(d, "weights.f64"), os.path.join(out, "weights.f64")
            )
        print(out, n)
