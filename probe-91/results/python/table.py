"""Python stop latency per run file: median, p90 and max from the deadline or signal to the exception."""

import json
import statistics
import sys
from pathlib import Path

print(
    "| workload | how | stops | median | p90 | max | returned first |\n|---|---|---|---|---|---|---|"
)
for path in sys.argv[1:]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    full = rows[0]["full_s"]
    for how in ("timeout", "sigint"):
        r = [x for x in rows[1:] if x["how"] == how]
        lat = sorted(x["latency_ms"] for x in r if x["latency_ms"] is not None)
        p90 = lat[min(len(lat) - 1, int(0.9 * len(lat)))]
        print(
            f"| {path.removesuffix('.jsonl')} ({full:.2f} s call) | {how} | {len(lat)} | {statistics.median(lat):.1f} ms | {p90:.1f} ms | {lat[-1]:.1f} ms | {sum(x['outcome'] == 'returned' for x in r)} |"
        )
