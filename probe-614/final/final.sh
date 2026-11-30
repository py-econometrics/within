#!/bin/bash
# #614 final round: baseline path (env off) vs extra blocks at scaling budget 16, same binary
# (f4e6d713 + approx-chol main), 8 threads, bench lock; rotated interleaved rounds, 5 below 4M rows, 3 at 4M+.
S=/private/tmp/claude-501/-Users-kristof-Projects-numfaber
PY=$S/77fa4b9e-b2ff-4812-a829-fbc369b7a0dd/scratchpad/venv-base/bin/python
RUN=$S/77fa4b9e-b2ff-4812-a829-fbc369b7a0dd/scratchpad/within-614/probe-614/run_one.py
B=/Users/kristof/Projects/numfaber/scripts/bench.py
P=$S/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels
Q=$S/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels
R=$PWD/panels
N=akm_sorting1e4_near_shared_year; M=akm_mobility0.001_near_shared_year; F=akm_mobility0.05_near_shared_year
small=($P/${N}_250k.npz $P/${N}_1000k.npz $P/akm_sorting1e4_independent_250k.npz $P/akm_sorting1e4_independent_1000k.npz
  $P/akm_sorting1e4_intercepts_250k.npz $P/akm_sorting1e4_intercepts_1000k.npz $P/akm_mobility1.0_near_shared_year_1000k.npz
  $P/${M}_250k.npz $P/${M}_1000k.npz
  $Q/${N}_250k_weighted.npz $Q/${N}_1000k_weighted.npz $Q/akm_sorting1e4_independent_250k_weighted.npz
  $Q/akm_sorting1e4_shared_year_250k_full.npz $Q/akm_sorting1e4_shared_year_1000k_full.npz
  $Q/akm_sorting1e4_experience_tenure_250k_full.npz $Q/akm_sorting1e4_experience_tenure_1000k_full.npz $Q/akm_mobility0.05_experience_tenure_250k_full.npz
  $Q/${F}_250k_full.npz $Q/${F}_1000k_full.npz $Q/${N}_250k_two.npz $Q/${N}_1000k_two.npz
  $Q/${N}_250k_worker_only.npz $Q/${N}_1000k_worker_only.npz $Q/${N}_250k_firm_only.npz $Q/${N}_1000k_firm_only.npz
  $Q/${N}_250k_multi.npz $Q/${N}_1000k_multi.npz $Q/nlswork_exp_tenure.npz $Q/nlswork_exp_shared.npz
  $R/akm_sorting1e4_near_two_1000k.npz $R/akm_sorting1e4_near_multi_1000k.npz)
large=($P/${N}_4000k.npz $P/${N}_10000k.npz $P/${M}_4000k.npz $P/${M}_10000k.npz $Q/${F}_4000k_full.npz
  $R/akm_sorting1e4_near_two_4000k.npz $Q/${N}_20000k_full.npz)
one() { # build round panel
  local env="PROBE_COARSE=climb"; [ $1 = cand ] && env="$env PROBE_BASIS=extra PROBE_EXTRA_SCALING=16 PROBE_EXTRA_SWAP=1"
  line=$(env $env python3 $B --log final_runs.log -- $PY -u run_warn.py $RUN $3 OL 2>>final_err.log)
  echo "$line" | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); r.pop('probe',None); r.update(build='$1',round=$2,env='$env'); print(json.dumps(r))" >> final.jsonl
}
pass() { # rounds panels...
  local n=$1; shift
  for r in $(seq 0 $((n-1))); do for p in "$@"; do
    if (( r % 2 )); then one cand $r $p; one base $r $p; else one base $r $p; one cand $r $p; fi
  done; done
}
pass 5 "${small[@]}"
pass 3 "${large[@]}"
# threads: candidate bits at 1 / 4 / 8 on the new panels
for p in $R/akm_sorting1e4_near_two_1000k.npz $R/akm_sorting1e4_near_multi_1000k.npz $Q/${N}_250k_weighted.npz $Q/${N}_250k_multi.npz; do
  for t in 1 4 8; do
    echo "$(basename $p) $t $(env PROBE_COARSE=climb PROBE_BASIS=extra PROBE_EXTRA_SCALING=16 PROBE_EXTRA_SWAP=1 PROBE_THREADS=$t python3 $B --log final_runs.log -- $PY -u run_warn.py $RUN $p OL 2>>final_err.log | python3 -c 'import json,sys; r=json.loads(sys.stdin.read()); print(r["iterations"][0], r["x_sha"])')" >> final_threads.txt
  done
done
echo DONE
