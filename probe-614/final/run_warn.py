# ruff: noqa
"""run_one.py under recorded warnings; prints run_one's JSON line plus the warning count and
the [probe-block] lines' per-block times (PROBE_COARSE)."""

import io, json, runpy, sys, warnings, contextlib

run_one = sys.argv.pop(1)
buf = io.StringIO()
with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter("always")
    with contextlib.redirect_stdout(buf):
        runpy.run_path(run_one, run_name="__main__")
rec = json.loads(buf.getvalue().strip().splitlines()[-1])
msgs = [str(w.message) for w in ws if issubclass(w.category, UserWarning)]
rec["warnings"] = len(msgs)
rec["warning_kinds"] = sorted({m.split(":")[0][:80] for m in msgs})
rec["warning_sample"] = msgs[:2]
print(json.dumps(rec))
