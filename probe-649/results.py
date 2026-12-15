"""The results guard for #660: run a batch-probe binary on the results inputs, or compare two runs.

  results.py run <binary> <data dir> <out.jsonl> [threads,...]   every input, mode batch (and single on one-column)
  results.py compare <base.jsonl> <cand.jsonl> [--bits]          same/differs per input, contract, relations

Inputs: <data>/hard/* (each case and its -perm twin) and the workload's cells at 100k but
mobility 0.05 (450 s in a dev build: it runs with the release binary, `run` with RESULTS_SLOW=1).
Progress: one line per run on stderr with k of n, elapsed and an estimate of what is left.
"""

import json
import os
import subprocess
import sys
import time


def inputs(data):
    hard = sorted(
        os.path.join(data, "hard", d) for d in os.listdir(os.path.join(data, "hard"))
    )
    cells = [
        "sorting1e4_near_shared",
        "mobility0.001_exp_tenure",
        "mobility1_intercepts",
    ]
    if os.environ.get("RESULTS_SLOW"):
        cells.append("mobility0.05_near_shared")
    return hard + [os.path.join(data, f"{c}_100000") for c in cells]


def run(binary, data, out, threads):
    plan = [
        (p, t, m)
        for t in threads
        for p in inputs(data)
        for m in ("batch", "single")
        if m == "batch" or p.endswith("one-column")
    ]
    t0 = time.time()
    with open(out, "a") as f:
        for i, (panel, t, mode) in enumerate(plan):
            env = dict(os.environ, RAYON_NUM_THREADS=str(t))
            p = subprocess.run(
                [binary, panel, mode],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            line = [row for row in p.stdout.splitlines() if row.startswith("RESULT ")]
            rec = (
                json.loads(line[0][7:])
                if line
                else {
                    "panel": os.path.basename(panel),
                    "mode": mode,
                    "threads": t,
                    "error": p.stderr[-400:],
                }
            )
            f.write(json.dumps(rec) + "\n")
            f.flush()
            el = time.time() - t0
            print(
                f"[{i + 1}/{len(plan)} {el:.0f}s ~{el / (i + 1) * (len(plan) - i - 1):.0f}s left] {rec['panel']} {mode} {t}T {rec.get('iters', rec.get('error'))}",
                file=sys.stderr,
                flush=True,
            )


def load(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[(r["panel"], r["mode"], r["threads"])] = r
    return out


def compare(base, cand, bits):
    b, c = load(base), load(cand)
    fails = []
    for key in sorted(c):
        rc, rb = c[key], b.get(key)
        if rb is None:
            print(f"{key}: no base run")
            continue
        if "error" in rc:
            fails.append(f"{key}: candidate failed: {rc['error'][-200:]}")
            continue
        same = rc["sum"] == rb["sum"]
        diff_cols = [
            j for j, (x, y) in enumerate(zip(rb["col_sums"], rc["col_sums"])) if x != y
        ]
        word = "same" if same else f"differs on columns {diff_cols}"
        conv = [
            j
            for j, (x, y) in enumerate(zip(rb["converged"], rc["converged"]))
            if x and not y
        ]
        worse = [
            j
            for j, (x, y) in enumerate(zip(rb["backward"], rc["backward"]))
            if y > max(2 * x, 1e-8)
        ]
        print(
            f"{key[0]:34s} {key[1]:6s} {key[2]}T  {word:24s} iters {rb['iters']} -> {rc['iters']}  backward max {max(rb['backward'], default=0):.2e} -> {max(rc['backward'], default=0):.2e}"
        )
        if conv:
            fails.append(f"{key}: columns {conv} lose their certificate")
        if worse:
            fails.append(f"{key}: columns {worse} backward error above 2x base and tol")
        if bits and not same:
            fails.append(f"{key}: bits differ where promised identical")
    # Relations: a -perm twin's columns reversed give the same per-column bits.
    for key, r in sorted(c.items()):
        if key[0].endswith("-perm") or "error" in r:
            continue
        twin = c.get((key[0] + "-perm", key[1], key[2]))
        if twin and "col_sums" in twin and r["col_sums"] != twin["col_sums"][::-1]:
            fails.append(f"{key}: permute-columns relation broken")
    # Threads: the same call's bits at every thread count.
    by = {}
    for (panel, mode, t), r in c.items():
        if "sum" in r:
            by.setdefault((panel, mode), {})[t] = r["sum"]
    for (panel, mode), sums in sorted(by.items()):
        if len(set(sums.values())) > 1:
            bt = {
                t: s
                for (p, m, t), r in b.items()
                if p == panel and m == mode
                for s in [r.get("sum")]
            }
            held = len(set(bt.values())) == 1 and len(bt) > 1
            fails.append(
                f"{panel} {mode}: bits differ across threads {sorted(sums)}"
                + (" (base holds)" if held else " (base too)")
            )
    print("\nFAIL\n  " + "\n  ".join(fails) if fails else "\nPASS")
    return not fails


if __name__ == "__main__":
    if sys.argv[1] == "run":
        threads = [
            int(t) for t in (sys.argv[5] if len(sys.argv) > 5 else "4").split(",")
        ]
        run(sys.argv[2], sys.argv[3], sys.argv[4], threads)
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3], "--bits" in sys.argv) else 1)
