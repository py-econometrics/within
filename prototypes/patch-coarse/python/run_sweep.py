"""Sweep cells, merge each run's COARSE_STATS stderr line into its JSON; append to sweep.jsonl."""

import json
import re
import subprocess
import sys

SP = "/private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad"
PY = f"{SP}/venv/bin/python"
out_path = sys.argv[1]
cells = [line.split() for line in sys.argv[2:]]

with open(out_path, "a") as out:
    for mobility, spec, n, config in cells:
        p = subprocess.run(
            [PY, f"{SP}/coarse_bench.py", mobility, spec, n, config],
            capture_output=True,
            text=True,
            timeout=3600,
        )
        rec = {
            "mobility": mobility,
            "spec": spec,
            "n_req": n,
            "config": config,
            "agg": __import__("os").environ.get("WITHIN_AGG", "1"),
        }
        lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
        if lines:
            rec.update(json.loads(lines[-1]))
        else:
            rec["error"] = (p.stderr or p.stdout)[-600:]
        for m in re.finditer(r"COARSE_STATS (.*)", p.stderr):
            for k, v in re.findall(r"(\w+)=(\S+)", m.group(1)):
                rec[f"c_{k}"] = v
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec), flush=True)
