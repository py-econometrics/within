#!/usr/bin/env python3
"""Interleave labelled probe binaries through numfaber's bench lock (aai-institute/inflight#54).

drive.py --out DIR --n 40000000,160000000 --schur approx,exact --rounds 3 LABEL=BINARY ...
         [--threads 12] [--micro LABEL=TESTBINARY ...]

Each round runs every binary once per (n, schur), alternating the label order every round; one
progress line per run in DIR/progress.log. --micro runs the key-band test binaries interleaved,
once per round.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path.home() / "Projects/numfaber/scripts/bench.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", default="40000000")
    ap.add_argument("--schur", default="approx")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", default=None)
    ap.add_argument("--micro", nargs="*", default=[])
    ap.add_argument("bins", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if a.threads:
        env["RAYON_NUM_THREADS"] = a.threads
    bins = [b.split("=", 1) for b in a.bins]
    micro = [b.split("=", 1) for b in a.micro]
    jobs = []
    for r in range(a.rounds):
        order = bins if r % 2 == 0 else bins[::-1]
        for n in a.n.split(","):
            for schur in a.schur.split(","):
                for label, path in order:
                    cmd = [
                        path,
                        "--n",
                        n,
                        "--schur",
                        schur,
                        "--label",
                        label,
                        "--out",
                        str(out / "results.jsonl"),
                    ]
                    jobs.append(("probe", label, cmd, f"n={n} schur={schur}"))
        for label, path in micro if r % 2 == 0 else micro[::-1]:
            cmd = [
                path,
                "probe_54_key_band",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ]
            jobs.append(("micro", label, cmd, "key-band"))
    start = time.time()
    for k, (kind, label, cmd, what) in enumerate(jobs, 1):
        jenv = dict(env, PROBE_LABEL=label, PROBE_OUT=str(out / "micro.jsonl"))
        with open(out / f"{kind}.stderr", "a") as err:
            code = subprocess.call(
                [
                    sys.executable,
                    "-u",
                    str(BENCH),
                    "--log",
                    str(out / "runs.log"),
                    "--",
                    *cmd,
                ],
                env=jenv,
                stdout=err,
                stderr=err,
            )
        el = time.time() - start
        with open(out / "progress.log", "a") as p:
            p.write(
                f"{time.strftime('%H:%M:%S')} run {k}/{len(jobs)} {kind} {label} {what} "
                f"exit={code} elapsed={el:.0f}s left~{el * (len(jobs) - k) / k:.0f}s\n"
            )
        if code != 0:
            sys.exit(f"{label} {what} exit {code}")


if __name__ == "__main__":
    main()
