#!/bin/bash
# Global scaling budget sweep (every block, ScalingConfig.max_iterations=k) on the #614 candidate
# (raw blocks replacing, PROBE_COARSE=climb); "cur" = main's blocks at 2048, raw blocks at 16. One pass each.
S=/private/tmp/claude-501/-Users-kristof-Projects-numfaber
PY=$S/77fa4b9e-b2ff-4812-a829-fbc369b7a0dd/scratchpad/venv-base/bin/python
B=/Users/kristof/Projects/numfaber/scripts/bench.py
out=$1; shift; builds=$BUILDS
for p in "$@"; do for b in $builds; do
  env="PROBE_COARSE=climb PROBE_BASIS=extra PROBE_EXTRA_SWAP=1"
  [ $b = cur ] && env="$env PROBE_EXTRA_SCALING=16" || env="$env PROBE_SCALING_ALL=${b#k}"
  line=$(env $env python3 $B --log sweep_runs.log -- $PY -u run_warn.py $PWD/run_one_k.py $p OL 2>>sweep_err.log)
  echo "$line" | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); r.pop('probe',None); r.update(build='$b',env='$env'); print(json.dumps(r))" >> $out
done; done
