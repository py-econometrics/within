#!/bin/zsh
cd /private/tmp/claude-501/-Users-kristof-Projects-numfaber/2d00e8bb-2c86-4177-b4c4-5533593f61d2/scratchpad/h614
B=(PROBE_COARSE=climb PROBE_BASIS=raw PROBE_RAW_GROUPED=0)
for p in akm_sorting1e4_near_shared_year_1000k_weighted akm_sorting1e4_independent_250k_weighted akm_sorting1e4_near_shared_year_1000k_firm_only akm_mobility0.05_near_shared_year_4000k_full; do
  wm=$(venv-cand/bin/python -I -c "import numpy as np;d=np.load('/private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels/'+'$p'+'.npz');z=d['slopes_1_0'];w=d['w'] if 'w' in d.files else np.ones_like(z);print(float((w*z).sum()/w.sum()))")
  for v in "final:PROBE_ORIGIN=mean PROBE_SAME_PAIRS=diag PROBE_RAW_ELIM=0" "wmean:PROBE_ORIGIN=$wm PROBE_SAME_PAIRS=diag PROBE_RAW_ELIM=0" "zero:PROBE_ORIGIN=zero PROBE_SAME_PAIRS=diag PROBE_RAW_ELIM=0" "elimraw:PROBE_ORIGIN=mean PROBE_SAME_PAIRS=diag PROBE_RAW_ELIM=1" "factored:PROBE_ORIGIN=mean PROBE_SAME_PAIRS=1 PROBE_RAW_ELIM=0" "nopairs:PROBE_ORIGIN=mean PROBE_SAME_PAIRS=0 PROBE_RAW_ELIM=0" "orth:PROBE_BASIS=orth"; do
    n=${v%%:*}; k=(${=v#*:})
    env RAYON_NUM_THREADS=8 $B $k venv-cand/bin/python -I tools/run_one.py /private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels/$p.npz OL | python3 -c "import json,sys;r=json.loads(sys.stdin.read());print('$p'[4:],'$n','wm=%.3f'%$wm,r['iterations'],r['certified'],'%.2fs'%r['solve'])"
  done
done | tee diag_cells.txt
