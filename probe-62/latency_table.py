"""Prototype for inflight#62: stop latency per config and phase, from stops.jsonl.
usage: latency_table.py <stops.jsonl>"""

import json
import statistics
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
cells = defaultdict(list)
missed = defaultdict(int)
for r in rows:
    key = (r["case"], r["threads"], r["precond"])
    if r.get("stopped"):
        cells[key + (r["phase"],)].append(r)
    else:
        missed[key] += 1
print(
    "| panel | threads | precond | phase | stops | latency median | p90 | max | first point seen at the max |"
)
print("|---|---|---|---|---|---|---|---|---|")
for key in sorted(cells):
    rs = cells[key]
    lat = sorted(r["latency_ms"] for r in rs)
    worst = max(rs, key=lambda r: r["latency_ms"])
    p90 = lat[min(len(lat) - 1, int(0.9 * len(lat)))]
    print(
        f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(rs)} | {statistics.median(lat):.1f} ms | {p90:.1f} ms | {lat[-1]:.1f} ms | {worst['seen_at']} |"
    )
for key, n in sorted(missed.items()):
    print(f"\n{key}: {n} raises landed after the call returned")
