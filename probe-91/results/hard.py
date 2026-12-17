"""Prototype for inflight#91: each hard case, base against the prototype at every log level,
batch and single, 1 and 4 threads: the checksum over every column's x and demeaned, same or differs."""

import json
import os
import subprocess

root = "/Users/kristof/Projects/proto-91"
base, cand = (
    f"{root}/base-within/target/release/batch-probe",
    f"{root}/within/target/release/batch-probe",
)
panels = sorted(os.listdir(f"{root}/hard/panels"))


def run(binary, panel, mode, threads, log=None):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    if log:
        env["PROBE_LOG"] = log
    out = subprocess.run(
        [binary, f"{root}/hard/panels/{panel}", mode],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout
    return json.loads(
        next(line for line in out.splitlines() if line.startswith("RESULT "))[7:]
    )


rows = []
for panel in panels:
    for mode in ("batch", "single"):
        for threads in (1, 4):
            b = run(base, panel, mode, threads)
            cells = []
            for log in (None, "warn", "info", "debug", "trace"):
                c = run(cand, panel, mode, threads, log)
                cells.append("same" if c["sum"] == b["sum"] else f"DIFFERS {c['sum']}")
            rows.append(
                f"| {panel} | {mode} | {threads} | {b['sum']} | "
                + " | ".join(cells)
                + " |"
            )
            print(rows[-1], flush=True)
with open(f"{root}/results/hard.md", "w") as f:
    f.write(
        "| case | mode | threads | main's checksum | none | warn | info | debug | trace |\n|---|---|---|---|---|---|---|---|---|\n"
    )
    f.write("\n".join(rows) + "\n")
