"""Interleaved Python gates: per round, each workload under main (at WARNING) and the prototype's
arms, the arms' order rotating each round; one JSON line per run on stdout."""

import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
base = "/Users/kristof/Projects/proto-91/base-within/.venv-base/bin/python"
cand = "/Users/kristof/Projects/proto-91/within/.venv-91/bin/python"
arms = (
    sys.argv[2].split(",")
    if len(sys.argv) > 2
    else ["base", "warn", "info", "debug", "bars", "trace"]
)
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
for r in range(rounds):
    order = arms[r % len(arms) :] + arms[: r % len(arms)]
    for workload in (
        sys.argv[3].split(",")
        if len(sys.argv) > 3
        else ["random10M-1", "random10M-8", "chain5M-1"]
    ):
        for arm in order:
            python, as_arm = (base, "warn") if arm == "base" else (cand, arm)
            out = subprocess.run(
                [python, here / "one.py", workload, as_arm],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            print(
                out.strip().replace('"arm": "warn"', '"arm": "base"')
                if arm == "base"
                else out.strip(),
                flush=True,
            )
