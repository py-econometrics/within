"""Prototype for inflight#62: main against the points with a token that never interrupts,
interleaved, one JSON line per run as compare.py reads them (case = panel/precond).
usage: overhead.py <base_harness> <cand_harness> <outdir> <rounds> <cfg> [<cfg> ...]
with each cfg "case:rows,threads,precond"; PROBE_PAIR=1 in the environment checks a deadline too."""

import json
import os
import subprocess
import sys
import time

base, cand, outdir, rounds = sys.argv[1:5]
cfgs = [c.split(",") for c in " ".join(sys.argv[5:]).split()]
bench = "/Users/kristof/Projects/numfaber/scripts/bench.py"
os.makedirs(outdir, exist_ok=True)
started = time.time()
total = int(rounds) * len(cfgs)
done = 0
for r in range(int(rounds)):
    for case, threads, precond in cfgs:
        arms = [("base", base), ("cand", cand)]
        if r % 2:
            arms.reverse()
        for arm, h in arms:
            env = dict(os.environ, ARM=arm)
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
            d = json.loads(out)
            d["case"] = f"{case}/{precond}"
            with open(f"{outdir}/{arm}.jsonl", "a") as f:
                f.write(json.dumps(d) + "\n")
        done += 1
        el = time.time() - started
        with open(f"{outdir}/progress.log", "a") as log:
            log.write(
                f"round {r + 1}/{rounds} {case} t{threads} {precond} ({done}/{total}) elapsed {el:.0f}s left ~{el / done * (total - done):.0f}s\n"
            )
