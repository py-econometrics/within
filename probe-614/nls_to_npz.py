# ruff: noqa
import sys, numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
df = pd.read_stata(src, convert_categoricals=False)[
    ["idcode", "ind_code", "year", "ln_wage", "ttl_exp", "tenure"]
].dropna()
codes = [
    pd.factorize(df[c])[0].astype(np.uint32) for c in ("idcode", "ind_code", "year")
]
y = df["ln_wage"].to_numpy(float)
for name, sl in {
    "exp_tenure": (df.ttl_exp, df.tenure),
    "exp_shared": (df.ttl_exp, df.ttl_exp),
}.items():
    a = {"y": y}
    for i, c in enumerate(codes):
        a[f"codes_{i}"] = c
    a["slopes_0_0"] = sl[0].to_numpy(float)
    a["slopes_1_0"] = sl[1].to_numpy(float)
    np.savez(f"{out}/nlswork_{name}.npz", **a)
    print(name, len(y), [int(c.max()) + 1 for c in codes])
