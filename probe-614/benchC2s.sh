#!/bin/zsh
# #614 folded C2 against the baseline, the panels that decide its cost: 1M and 4M, 3 interleaved rotated rounds.
H=${0:a:h}; cd $H
P=/private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels
Q=/private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels
N=akm_sorting1e4_near_shared_year; M=akm_mobility0.001_near_shared_year; F=akm_mobility0.05_near_shared_year
python3 tools/bench.py c2s 3 3 "base:OL|PROBE_COARSE=climb;cand:OL|PROBE_COARSE=climb PROBE_BASIS=extra" \
  $P/${N}_1000k.npz $P/${N}_4000k.npz $P/akm_sorting1e4_independent_1000k.npz $P/akm_sorting1e4_intercepts_1000k.npz \
  $P/akm_mobility1.0_near_shared_year_1000k.npz $P/${M}_1000k.npz $P/${M}_4000k.npz $Q/${F}_1000k_full.npz $Q/${F}_4000k_full.npz \
  $Q/${N}_1000k_weighted.npz $Q/akm_sorting1e4_independent_250k_weighted.npz $Q/akm_sorting1e4_shared_year_1000k_full.npz \
  $Q/akm_sorting1e4_experience_tenure_1000k_full.npz $Q/${N}_1000k_two.npz $Q/${N}_1000k_multi.npz $Q/${N}_1000k_firm_only.npz
echo BENCH_DONE c2s $(date +%T)
