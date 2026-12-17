"""The stops campaign as #62's table: per config and phase raised in, latency median, p90 and max."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

rows = defaultdict(list)
late = defaultdict(int)
for line in Path("stops/stops.jsonl").read_text().splitlines():
    r = json.loads(line)
    key = (r["case"], r["threads"])
    if not r["stopped"]:
        late[key] += 1
        continue
    rows[key + (r["phase"],)].append(r["latency_ms"])
print(
    "| panel/precond | threads | phase | stops | median | p90 | max |\n|---|---|---|---|---|---|---|"
)
for k in sorted(rows):
    v = sorted(rows[k])
    p90 = v[min(len(v) - 1, int(0.9 * len(v)))]
    print(
        f"| {k[0]} | {k[1]} | {k[2]} | {len(v)} | {statistics.median(v):.1f} ms | {p90:.1f} ms | {max(v):.1f} ms |"
    )
for k, n in late.items():
    print(f"\n{k[0]}, {k[1]} threads: {n} raises landed after the call returned")
