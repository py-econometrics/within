#!/bin/zsh
# #614's untested cells: final candidate against the baseline, interleaved rotated rounds, 5 below 4M rows and 3 at 4M and above.
H=${0:a:h}; cd $H
P=/private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels
C="PROBE_COARSE=climb PROBE_BASIS=raw PROBE_ORIGIN=mean PROBE_SAME_PAIRS=diag PROBE_RAW_ELIM=0 PROBE_RAW_GROUPED=0"
N=akm_sorting1e4_near_shared_year; M=akm_mobility0.05_near_shared_year
python3 tools/bench.py cells 5 3 "base:OL|PROBE_COARSE=climb;cand:OL|$C" \
  $P/${N}_250k_weighted.npz $P/${N}_1000k_weighted.npz $P/akm_sorting1e4_independent_250k_weighted.npz \
  $P/akm_sorting1e4_shared_year_250k_full.npz $P/akm_sorting1e4_shared_year_1000k_full.npz \
  $P/akm_sorting1e4_experience_tenure_250k_full.npz $P/akm_sorting1e4_experience_tenure_1000k_full.npz $P/akm_mobility0.05_experience_tenure_250k_full.npz \
  $P/${M}_250k_full.npz $P/${M}_1000k_full.npz $P/${M}_4000k_full.npz \
  $P/${N}_250k_two.npz $P/${N}_1000k_two.npz \
  $P/${N}_250k_worker_only.npz $P/${N}_1000k_worker_only.npz $P/${N}_250k_firm_only.npz $P/${N}_1000k_firm_only.npz \
  $P/${N}_250k_multi.npz $P/${N}_1000k_multi.npz \
  $P/nlswork_exp_tenure.npz $P/nlswork_exp_shared.npz \
  $P/${N}_20000k_full.npz
echo BENCH_DONE
