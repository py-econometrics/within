"""Per arm against main: per case, threads and phase, instructions and median wall ratio, and
whether the arm's wall range overlaps main's (within spread) or lies above it (slower)."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load(p):
    d = defaultdict(list)
    for line in Path(p).read_text().splitlines():
        r = json.loads(line)
        d[(r["case"], r["threads"])].append(r)
    return d


out = []
for scale in sys.argv[1:]:
    base = load(f"{scale}/base.jsonl")
    for arm in ("none", "warn", "info", "debug", "trace"):
        cand = load(f"{scale}/{arm}.jsonl")
        for key in sorted(base):
            b, c = base[key], cand[key]
            same = all(x["checksum"] == b[0]["checksum"] for x in b + c)
            cells = []
            for ph in ("setup", "solve"):
                bi = statistics.median(r["phases"][ph]["instructions"] for r in b)
                ci = statistics.median(r["phases"][ph]["instructions"] for r in c)
                bw = [r["phases"][ph]["wall_s"] for r in b]
                cw = [r["phases"][ph]["wall_s"] for r in c]
                verdict = (
                    "slower"
                    if min(cw) > max(bw)
                    else ("faster" if max(cw) < min(bw) else "spread")
                )
                cells.append(
                    f"{ci / bi:.3f} / {statistics.median(cw) / statistics.median(bw):.3f} {verdict}"
                )
            out.append(
                f"| {scale} | {arm} | {key[0]} | {key[1]} | {'same' if same else 'DIFFERS'} | "
                + " | ".join(cells)
                + " |"
            )
print(
    "| scale | arm | case | threads | checksum | setup ins / wall | solve ins / wall |\n|---|---|---|---|---|---|---|"
)
print("\n".join(out))
