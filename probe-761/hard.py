"""Bit identity on the hard panels: hard.py <main binary> <prototype binary> <panels dir> <out.md>.
Every panel, batch and single, both preconditioners, 1 and 4 threads; the prototype unheard and at
every log level. At most 4 threads run at once."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product

main, proto, panels, out = sys.argv[1:]
LOGS = (None, "warn", "info", "debug", "trace")


def run(binary, case, threads, precond, log=None):
    env = dict(os.environ, HARD=panels, RAYON_NUM_THREADS=str(threads))
    env.pop("LOG", None)
    if log:
        env["LOG"] = log
    done = subprocess.run(
        [binary, "time", case, str(threads), precond],
        capture_output=True,
        text=True,
        env=env,
    )
    if done.returncode:
        return {"checksum": "FAILED " + done.stderr.strip().splitlines()[-1][:80]}
    return json.loads(done.stdout)


def row(config):
    panel, mode, precond, threads = config
    case = f"hard:{panel}:{mode}"
    base = run(main, case, threads, precond)
    cells = []
    for log in LOGS:
        r = run(proto, case, threads, precond, log)
        same = all(
            r.get(k) == base.get(k) for k in ("checksum", "iterations", "converged")
        )
        cells.append("same" if same else f"DIFFERS {r['checksum']}")
    return config, base, cells


configs = list(
    product(
        sorted(os.listdir(panels)), ("batch", "single"), ("schwarz", "default"), (1, 4)
    )
)
rows = []
for threads, at_once in ((1, 4), (4, 1)):
    with ThreadPoolExecutor(at_once) as pool:
        rows += pool.map(row, [c for c in configs if c[3] == threads])
rows.sort(key=lambda r: r[0])
bad = sum(c != "same" for r in rows for c in r[2])
with open(out, "w") as f:
    f.write(
        "| case | calls | preconditioner | threads | main's checksum | iterations | none | warn | info | debug | trace |\n"
    )
    f.write("|" + "---|" * 11 + "\n")
    for (panel, mode, precond, threads), base, cells in rows:
        its = base.get("iterations", "")
        f.write(
            f"| {panel} | {mode} | {precond} | {threads} | {base['checksum']} | {its} | {' | '.join(cells)} |\n"
        )
print(f"{len(rows)} configs, {len(rows) * len(LOGS)} comparisons, {bad} differ")
