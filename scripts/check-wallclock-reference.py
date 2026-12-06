#!/usr/bin/env python3
"""Tier-2 wall-clock perf alert (#147), NON-blocking.

Compares the best wall-clock time of the 1M-row 3FE solve (from the
`wallclock_1m3fe` bench harness) against a committed, FIXED reference. A
regression beyond the reference's threshold raises a GitHub job-summary alert
naming the merge. This script NEVER exits nonzero: a wall-clock signal on shared
CI runners is advisory, not a build gate. Use --update to bootstrap/refresh the
committed reference on CI hardware.

References are kept per runner CPU. Hosted `ubuntu-latest` runners come on
more than one CPU model, and the same commit measured ~53 ms on one and ~100 ms
on another, so a run is only compared against a reference taken on the same
CPU model and vCPU count.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_REFERENCE = "benches/wallclock_reference.json"


def emit(markdown: str) -> None:
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")
    print(markdown)


def set_output(name: str, value: str) -> None:
    """Hand a value to later workflow steps and jobs (no-op outside Actions)."""
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or "unknown CPU"


def runner_cpu() -> str:
    """The key a reference is stored under: CPU model and vCPU count."""
    return f"{cpu_model()} x{os.cpu_count()}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", default=DEFAULT_REFERENCE)
    p.add_argument(
        "--measured-ns",
        type=float,
        required=True,
        help="best wall-clock nanoseconds emitted by the wallclock_1m3fe harness",
    )
    p.add_argument("--commit", default=os.environ.get("GITHUB_SHA", "(local run)"))
    p.add_argument(
        "--cpu",
        default=None,
        help="reference key to use instead of this machine's detected CPU",
    )
    p.add_argument(
        "--update",
        action="store_true",
        help="refresh this CPU's reference if the measured time clears the noise floor, then exit",
    )
    args = p.parse_args()

    ref_path = Path(args.reference)
    reference = json.loads(ref_path.read_text())
    references = reference.setdefault("references", {})
    cpu = args.cpu or runner_cpu()
    measured = args.measured_ns
    measured_ms = measured / 1e6
    baseline = references.get(cpu, {}).get("best_ns")

    if args.update:
        min_delta_pct = float(reference.get("refresh_min_delta_pct", 10.0))
        if baseline:
            delta_pct = (measured - baseline) / baseline * 100.0
            if abs(delta_pct) <= min_delta_pct:
                emit(
                    f"Reference for `{cpu}` unchanged: {measured_ms:.1f} ms vs "
                    f"{baseline / 1e6:.1f} ms ({delta_pct:+.1f}%) is inside the "
                    f"±{min_delta_pct:.0f}% refresh floor."
                )
                return 0
        references[cpu] = {"best_ns": round(measured, 3), "commit": args.commit}
        reference["references"] = dict(sorted(references.items()))
        ref_path.write_text(json.dumps(reference, indent=2) + "\n")
        emit(
            f"Updated wall-clock reference for `{cpu}` to {measured_ms:.1f} ms (best of runs)."
        )
        return 0

    # A CPU met for the first time gets this run's measurement as its
    # reference: Perf Alert's record job pushes it to this branch for review.
    branch = "perf/reference-new-" + re.sub(r"[^a-z0-9]+", "-", cpu.lower()).strip("-")
    set_output("cpu", cpu)
    set_output("has_reference", "true" if baseline else "false")
    set_output("reference_branch", branch)

    if not baseline:
        known = ", ".join(f"`{k}`" for k in references) or "none yet"
        emit(
            f"⚠️ **No perf reference for this runner's CPU** (`{cpu}`). "
            f"Measured {measured_ms:.1f} ms; nothing to compare against. "
            f"CPUs with a reference: {known}. The record job pushes this "
            f"measurement to `{branch}` as the new CPU's reference, for review."
        )
        return 0

    threshold_pct = float(reference.get("threshold_pct", 25.0))
    delta_pct = (measured - baseline) / baseline * 100.0
    baseline_ms = baseline / 1e6

    if delta_pct > threshold_pct:
        emit(
            f"## 🚨 Wall-clock perf regression (non-blocking)\n\n"
            f"Merge `{args.commit}` slowed the 1M-row 3FE solve.\n\n"
            f"| metric | value |\n|---|---|\n"
            f"| runner CPU | `{cpu}` |\n"
            f"| best (this merge) | {measured_ms:.1f} ms |\n"
            f"| reference (same CPU) | {baseline_ms:.1f} ms |\n"
            f"| change | +{delta_pct:.1f}% |\n"
            f"| threshold | +{threshold_pct:.1f}% |\n\n"
            f"If this cost is expected, refresh the reference via the "
            f"**Perf Reference** workflow."
        )
    else:
        emit(
            f"✅ Wall-clock within reference on `{cpu}`: {measured_ms:.1f} ms vs "
            f"{baseline_ms:.1f} ms ({delta_pct:+.1f}%, threshold +{threshold_pct:.1f}%)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
