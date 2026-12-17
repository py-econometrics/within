"""Prototype for inflight#91: main against the prototype with no listener and at each log level,
interleaved (the arms' order rotates each round), one JSON line per run as compare.py reads them.
usage: gates.py <outdir> <rounds> <cfg> [<cfg> ...], each cfg "case:rows,threads,precond"."""

import json
import os
import subprocess
import sys
import time

root = "/Users/kristof/Projects/proto-91"
base = f"{root}/base-within/probe-91/harness/target/release/harness-91"
cand = f"{root}/within/probe-91/harness/target/release/harness-91"
bench = "/Users/kristof/Projects/numfaber/scripts/bench.py"
outdir, rounds = sys.argv[1], int(sys.argv[2])
cfgs = [c.split(",") for c in sys.argv[3:]]
arms = [
    ("base", base, None),
    ("none", cand, None),
    ("warn", cand, "warn"),
    ("info", cand, "info"),
    ("debug", cand, "debug"),
    ("trace", cand, "trace"),
]
os.makedirs(outdir, exist_ok=True)
started, done, total = time.time(), 0, rounds * len(cfgs)
for r in range(rounds):
    for case, threads, precond in cfgs:
        k = r % len(arms)
        for arm, h, log in arms[k:] + arms[:k]:
            env = dict(os.environ, ARM=arm)
            env.pop("LOG", None)
            if log:
                env["LOG"] = log
            out = subprocess.run(
                [
                    sys.executable,
                    bench,
                    "--log",
                    f"{outdir}/runs.log",
                    "--",
                    h,
                    "time",
                    case,
                    threads,
                    precond,
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            ).stdout
            with open(f"{outdir}/{arm}.jsonl", "a") as f:
                f.write(json.dumps(json.loads(out)) + "\n")
        done += 1
        el = time.time() - started
        with open(f"{outdir}/progress.log", "a") as f:
            f.write(
                f"round {r + 1}/{rounds} {case} t{threads} {precond} ({done}/{total}) elapsed {el:.0f}s left ~{el / done * (total - done):.0f}s\n"
            )
