#!/bin/zsh
# #614's untested cells: the final candidate's result bits at 1, 4 and 8 threads.
H=${0:a:h}; cd $H
P=/private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels
C=(PROBE_COARSE=climb PROBE_BASIS=raw PROBE_ORIGIN=mean PROBE_SAME_PAIRS=diag PROBE_RAW_ELIM=0 PROBE_RAW_GROUPED=0)
for p in akm_sorting1e4_near_shared_year_250k_weighted akm_sorting1e4_shared_year_250k_full akm_sorting1e4_experience_tenure_250k_full \
         akm_mobility0.05_near_shared_year_250k_full akm_sorting1e4_near_shared_year_250k_two akm_sorting1e4_near_shared_year_250k_worker_only \
         akm_sorting1e4_near_shared_year_250k_firm_only akm_sorting1e4_near_shared_year_250k_multi nlswork_exp_tenure nlswork_exp_shared; do
  for t in 1 4 8; do
    env RAYON_NUM_THREADS=$t PROBE_THREADS=$t $C venv-cand/bin/python -I tools/run_one.py $P/$p.npz OL | python3 -c "import json,sys;r=json.loads(sys.stdin.read());print('$p',$t,r['iterations'],r['certified'],r['x_sha'])"
  done
done | tee threads_cells.txt
