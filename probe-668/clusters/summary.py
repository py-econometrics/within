"""#668 step 4: one row per panel from run.sh's logs (medians over the repeats).

python summary.py <log>...
"""

import re
import statistics as st
import sys
from collections import defaultdict

kv = re.compile(r"(\w+)=(\S+)")
runs, panels, sweeps, loads = defaultdict(lambda: defaultdict(list)), {}, {}, {}
for path in sys.argv[1:]:
    for line in open(path):
        tag, _, rest = line.partition(" ")
        name = rest.split(" ", 1)[0]
        f = dict(kv.findall(rest))
        if tag == "PANEL":
            panels[name] = f
        elif tag == "SWEEP":
            sweeps[name] = f
        elif tag == "LOAD":
            loads[name] = rest.split()[1]
        elif tag == "RESULT" and "its" in f:
            runs[name][f["arm"]].append(f)


def med(rs, key):
    return st.median(float(r[key]) for r in rs)


def size(name):
    return int(name.split("_")[1])


print(
    "panel n_obs live | its: within schwarz clusters | ms/it: within schwarz clusters (sweep share) | "
    "solve s: schwarz clusters | work ratio: harness, within-native | its ratio | load"
)
for name in sorted(runs, key=lambda x: (x.split("_")[0], size(x))):
    r, p, s = runs[name], panels[name], sweeps.get(name, {})
    w, m, c = r.get("within"), r.get("schwarz"), r.get("clusters")
    if not (m and c):
        continue
    its_m, its_c = med(m, "its"), med(c, "its")
    t_m, t_c = med(m, "solve_s"), med(c, "solve_s")
    ms_m, ms_c = med(m, "ms_it"), med(c, "ms_it")
    sweep_ms = 1e3 * med(c, "sweep_s") / its_c
    # within-native: within's own time per iteration, plus the sweep's measured time per iteration
    if w:
        ms_w, its_w = med(w, "ms_it"), med(w, "its")
        native = (its_w * ms_w) / (its_c * (ms_w + sweep_ms))
        wcols = f"{its_w:.0f}", f"{ms_w:.3f}", f"{native:.2f}"
    else:
        wcols = "-", "-", "-"
    print(
        f"{name} {p['n_obs']} {p['live']} | {wcols[0]} {its_m:.0f} {its_c:.0f} | "
        f"{wcols[1]} {ms_m:.3f} {ms_c:.3f} ({sweep_ms / ms_c:.0%}) | {t_m:.2f} {t_c:.2f} | "
        f"{t_m / t_c:.2f} {wcols[2]} | {its_m / its_c:.2f} | {loads.get(name, '?')}"
    )
print()
print(
    "panel | windows dofs_mean max colours | nnzS/obs work/apply(nnzS) inv/obs sweep B/obs | sweep build s, within build s | stops"
)
for name in sorted(sweeps, key=lambda x: (x.split("_")[0], size(x))):
    s, p, r = sweeps[name], panels[name], runs[name]
    stops = {
        a: ",".join(sorted({x.get("stop", x.get("converged", "?")) for x in rs}))
        for a, rs in r.items()
    }
    print(
        f"{name} | {s['windows']} {s['dofs_mean']} {s['dofs_max']} {s['colours']} | {s['nnzS_per_obs']} "
        f"{s['work_per_apply_nnzS']} {s['inv_values_per_obs']} {s['bytes_per_obs']} | {s['build_s']} {p['within_build_s']} | {stops}"
    )
