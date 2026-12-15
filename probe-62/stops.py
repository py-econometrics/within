"""Prototype for inflight#62: raise the stop at uniform random instants over a run and record
the latency from the raise to the call's return. usage: stops.py <harness> <case> <threads>
<precond> <n> <out.jsonl>"""

import json
import random
import subprocess
import sys
import time

harness, case, threads, precond, n, out = sys.argv[1:7]
n = int(n)
env = {"ARM": "cand", "PATH": "/usr/bin:/bin"}
total = json.loads(
    subprocess.run(
        [harness, "time", case, threads, precond],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout
)
span = sum(p["wall_s"] for p in total["phases"].values()) * 1e3
rng = random.Random(62)
started = time.time()
with open(out, "a") as f, open(out + ".progress", "a") as log:
    for k in range(n):
        at = rng.uniform(0, span)
        r = subprocess.run(
            [harness, "stop", case, threads, precond, f"{at:.3f}"],
            capture_output=True,
            text=True,
            env=env,
        )
        line = r.stdout.strip() or json.dumps(
            {"error": r.stderr[-400:], "stop_at_ms": at}
        )
        f.write(line + "\n")
        f.flush()
        el = time.time() - started
        log.write(
            f"{case} t{threads} {precond} stop {k + 1}/{n} elapsed {el:.0f}s left ~{el / (k + 1) * (n - k - 1):.0f}s\n"
        )
        log.flush()
