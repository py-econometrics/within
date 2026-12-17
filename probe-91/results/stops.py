"""Prototype for inflight#91: stop latency with within's Control, as #62's probe measured it.
Per config, a flag raised at uniform random instants over design + setup + solve; latency from the
raise to the call's return. Then one trace per config: the longest gap between checks per phase."""

import json
import os
import random
import subprocess
import sys
import time

h = "/Users/kristof/Projects/proto-91/within/probe-91/harness/target/release/harness-91"
cfgs = [
    ("difficult:10000000", 1, "default"),
    ("difficult:10000000", 4, "default"),
    ("difficult:10000000", 1, "schwarz"),
    ("difficult:10000000", 4, "schwarz"),
    ("random:10000000", 4, "default"),
    ("slopes:1000000", 4, "default"),
]
stops = int(sys.argv[1]) if len(sys.argv) > 1 else 40
random.seed(91)
os.makedirs("stops", exist_ok=True)
started = time.time()
for k, (case, t, pc) in enumerate(cfgs):
    trace = json.loads(
        subprocess.run(
            [h, "trace", case, str(t), pc], capture_output=True, text=True, check=True
        ).stdout
    )
    with open("stops/trace.jsonl", "a") as f:
        f.write(json.dumps(trace) + "\n")
    whole = sum(trace["phase_ms"].values())
    for i in range(stops):
        at = random.uniform(0, whole)
        out = subprocess.run(
            [h, "stop", case, str(t), pc, f"{at:.2f}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        with open("stops/stops.jsonl", "a") as f:
            f.write(out)
    with open("stops/progress.log", "a") as f:
        el = time.time() - started
        f.write(
            f"{case} t{t} {pc} done ({k + 1}/{len(cfgs)}) elapsed {el:.0f}s left ~{el / (k + 1) * (len(cfgs) - k - 1):.0f}s\n"
        )
