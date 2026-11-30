#!/bin/bash
# usage: drive.sh OUT ROUNDS panel... ; interleaves main (2048) and k16 per round, rotating order.
S=/private/tmp/claude-501/-Users-kristof-Projects-numfaber
PY=$S/77fa4b9e-b2ff-4812-a829-fbc369b7a0dd/scratchpad/venv-base/bin/python
RUN=$S/77fa4b9e-b2ff-4812-a829-fbc369b7a0dd/scratchpad/within-614/probe-614/run_one.py
B=/Users/kristof/Projects/numfaber/scripts/bench.py
out=$1; rounds=$2; builds=${BUILDS:-main k16}; shift 2
for r in $(seq 0 $((rounds-1))); do
  for p in "$@"; do
    order=$builds; (( r % 2 )) && order=$(echo $builds | tr " " "\n" | tail -r | tr "\n" " ")
    for b in $order; do
      env=""; [ $b != main ] && env="PROBE_EXTRA_SCALING=${b#k}"
      line=$(env PROBE_BASIS=extra PROBE_COARSE=climb $env python3 $B --log runs.log -- $PY -u run_warn.py $RUN $p OL 2>>err.log)
      echo "$line" | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); r.pop('probe',None); r.update(build='$b',round=$r,env='$env'); print(json.dumps(r))" >> $out
    done
  done
done
