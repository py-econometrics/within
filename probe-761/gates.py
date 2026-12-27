"""Speed per phase, main against the prototype, interleaved:
gates.py <main binary> <prototype binary> <out.jsonl> <rounds> <arms> <case> [<case> ...]
arms: comma list of main,none,info,debug,trace; case: <case>@<threads>@<precond>."""

import os
import subprocess
import sys

main, proto, out, rounds, arms, *cases = sys.argv[1:]
arms = arms.split(",")
for i in range(int(rounds)):
    for case in cases:
        name, threads, precond = case.split("@")
        for arm in arms[i % len(arms) :] + arms[: i % len(arms)]:
            env = dict(os.environ, ARM=arm)
            env.pop("LOG", None)
            if arm in ("warn", "info", "debug", "trace"):
                env["LOG"] = arm
            line = subprocess.run(
                [main if arm == "main" else proto, "time", name, threads, precond],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            ).stdout
            with open(out, "a") as f:
                f.write(line)
print("done", out)
