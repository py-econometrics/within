"""How long a stop takes, at random times over the call:
stops.py <prototype binary> <out.jsonl> <stops> <case>@<threads>@<precond> ..."""

import json
import os
import random
import subprocess
import sys
from statistics import median

proto, out, stops, *cases = sys.argv[1:]
random.seed(761)
env = dict(os.environ, ARM="none")
env.pop("LOG", None)


def call(mode, case, *more):
    name, threads, precond = case.split("@")
    done = subprocess.run(
        [proto, mode, name, threads, precond, *more],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return json.loads(done.stdout)


for case in cases:
    phases = call("time", case)["phases"]
    length = (phases["setup"]["wall_s"] + phases["solve"]["wall_s"]) * 1e3
    for i in range(int(stops)):
        at = length * (i + random.random()) / int(stops)
        r = call("stop", case, f"{at:.1f}")
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")

rows = {}
for line in open(out):
    r = json.loads(line)
    if r["stopped"]:
        rows.setdefault((r["case"], r["threads"], r["phase"]), []).append(r)
print(
    "| case | threads | phase | stops | median ms | worst ms | load |\n|" + "---|" * 7
)
for (case, threads, phase), rs in rows.items():
    ms, load = [r["latency_ms"] for r in rs], [r["load"] for r in rs]
    print(
        f"| {case} | {threads} | {phase} | {len(ms)} | {median(ms):.1f} | {max(ms):.1f} | {min(load):.0f}–{max(load):.0f} |"
    )
