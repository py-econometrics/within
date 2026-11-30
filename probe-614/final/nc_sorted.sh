#!/bin/bash
# Without #607's rigid coarse rung (PROBE_COARSE=off): baseline vs #614 candidate (raw blocks replacing, budget 16)
# on the cells where the rung builds. 3 rotated rounds below 4M rows, 1 at 4M+.
S=/private/tmp/claude-501/-Users-kristof-Projects-numfaber
PY=$S/77fa4b9e-b2ff-4812-a829-fbc369b7a0dd/scratchpad/venv-base/bin/python
RUN=$S/77fa4b9e-b2ff-4812-a829-fbc369b7a0dd/scratchpad/within-614/probe-614/run_one.py
B=/Users/kristof/Projects/numfaber/scripts/bench.py
P=$S/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels
Q=$S/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels
M=akm_mobility0.001_near_shared_year; F=akm_mobility0.05_near_shared_year
small=(/private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels/akm_sorting1e4_near_shared_year_250k.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels/akm_sorting1e4_near_shared_year_1000k.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels/akm_sorting1e4_near_shared_year_1000k_weighted.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels/akm_sorting1e4_near_shared_year_1000k_two.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels/akm_sorting1e4_near_shared_year_1000k_multi.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels/akm_sorting1e4_shared_year_1000k_full.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/1660cefa-12ce-41c4-b1f0-05545b636358/scratchpad/check/panels/akm_sorting1e4_near_two_1000k.npz)
large=(/private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels/akm_sorting1e4_near_shared_year_4000k.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels/akm_sorting1e4_near_shared_year_10000k.npz)
one() {
  local env="PROBE_COARSE=off"; [ $1 = cand ] && env="$env PROBE_BASIS=extra PROBE_EXTRA_SCALING=16 PROBE_EXTRA_SWAP=1"
  line=$(env $env python3 $B --log nc_runs.log -- $PY -u run_warn.py $RUN $3 OL 2>>nc_err.log)
  echo "$line" | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); r.pop('probe',None); r.update(build='$1',round=$2,env='$env'); print(json.dumps(r))" >> nocoarse.jsonl
}
pass() { local n=$1; shift; for r in $(seq 0 $((n-1))); do for p in "$@"; do
  if (( r % 2 )); then one cand $r $p; one base $r $p; else one base $r $p; one cand $r $p; fi; done; done; }
pass 1 "${small[@]}"
pass 1 "${large[@]}"
echo DONE
