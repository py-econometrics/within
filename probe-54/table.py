#!/usr/bin/env python3
"""Results table for aai-institute/inflight#54: table.py DIR [--base LABEL] > DIR/table.md

Medians [min–max] per label, per scale, Schur mode and thread count: phase seconds, steps, peaks
(B/obs by a counting allocator, capacities, the panel's 20 B/obs input included), and bits
against the base label.
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1])
base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "base"
DESIGN = (
    "pre_grouping",
    "grouping_pass1",
    "grouping_pass2",
    "grouping",
    "gathers",
    "term_reductions",
    "design",
)


def fmt(v, p=3):
    return f"{st.median(v):.{p}f} [{min(v):.{p}f}–{max(v):.{p}f}]" if v else "–"


def notes(r, pred):
    return sum(v for k, vs in r["notes"].items() if pred(k) for v in vs)


def largest(r, name):
    # The step on the widest block (largest tag): the firm pair.
    hits = [
        (int(k.split("/")[1]), max(vs))
        for k, vs in r["notes"].items()
        if k.startswith(name + "/")
    ]
    return max(hits)[1] if hits else 0.0


runs = (
    [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines()]
    if (d / "results.jsonl").exists()
    else []
)
groups = defaultdict(lambda: defaultdict(list))
for r in runs:
    groups[(r["n"], r["schur"], r["threads"])][r["label"]].append(r)
for (n, schur, threads), by_label in sorted(groups.items()):
    labels = sorted(by_label, key=lambda lab: (lab != base, lab))
    base_sums = {r["checksum"] for r in by_label.get(base, [])}
    rows = defaultdict(dict)
    for label in labels:
        rs = by_label[label]

        def ph(k, i, rs=rs):
            return [r["phases"][k][i] for r in rs if k in r["phases"]]

        sums = {r["checksum"] for r in rs}
        rows["runs"][label] = str(len(rs))
        rows["bits"][label] = (
            f"{len(sums)} checksum(s)"
            if label == base
            else "same"
            if sums <= base_sums and base_sums
            else "DIFFERS"
        )
        rows["design s"][label] = fmt(
            [sum(r["phases"][k][0] for k in DESIGN if k in r["phases"]) for r in rs]
        )
        for k in DESIGN:
            if any(k in r["phases"] for r in rs):
                rows[f"· {k} s"][label] = fmt(ph(k, 0))
        rows["· · sort term's gather s"][label] = fmt(
            [notes(r, lambda k: k == "gather/0") for r in rs]
        )
        rows["setup s"][label] = fmt(ph("setup", 0))
        rows["· largest exact transpose s"][label] = fmt(
            [largest(r, "exact_transpose") for r in rs]
        )
        rows["· largest exact formation s"][label] = fmt(
            [largest(r, "exact_formation") for r in rs]
        )
        rows["· all exact transposes s"][label] = fmt(
            [notes(r, lambda k: k.startswith("exact_transpose/")) for r in rs]
        )
        rows["solve s"][label] = fmt(ph("solve", 0))
        rows["· scatter (permute_out) s"][label] = fmt(
            [notes(r, lambda k: k.startswith("permute_out")) for r in rs]
        )
        rows["· gather (permute_in) s"][label] = fmt(
            [notes(r, lambda k: k.startswith("permute_in")) for r in rs]
        )
        rows["iterations"][label] = fmt([r["iters"] for r in rs], 0)
        rows["peak design B/obs"][label] = fmt(
            [
                max(r["phases"][k][1] for k in ("design", *DESIGN) if k in r["phases"])
                for r in rs
            ],
            2,
        )
        rows["peak setup B/obs"][label] = fmt(ph("setup", 1), 2)
        rows["peak solve B/obs"][label] = fmt(ph("solve", 1), 2)
    print(f"\n### {n // 1_000_000}M rows, {schur} Schur, {threads} threads\n")
    print("| | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for k, v in rows.items():
        print(f"| {k} | " + " | ".join(v.get(lab, "–") for lab in labels) + " |")

if (d / "micro.jsonl").exists():
    m = defaultdict(lambda: defaultdict(list))
    for line in (d / "micro.jsonl").read_text().splitlines():
        r = json.loads(line)
        m[(r["keys_log2"], r["spread"])][r["label"]].append(r)
    labels = sorted(
        {lab for v in m.values() for lab in v}, key=lambda lab: (lab != base, lab)
    )
    print(
        "\n### Key-band micro, 40M rows: seconds, median of 5 per run, median [min–max] over runs\n"
    )
    print("| keys | spread | " + " | ".join(labels) + " | bits |")
    print("|---|---|" + "---|" * len(labels) + "---|")
    for (b, sp), by in sorted(m.items()):
        cells = [fmt([r["secs"][0] for r in by.get(lab, [])], 4) for lab in labels]
        sums = {r["checksum"] for lab in labels for r in by.get(lab, [])}
        print(
            f"| 2^{b} | {sp} | "
            + " | ".join(cells)
            + f" | {'same' if len(sums) == 1 else 'DIFFERS'} |"
        )
