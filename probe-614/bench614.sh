#!/bin/zsh
# #614 timed runs: interleaved rotated rounds, 5 below 4M rows and 3 at 4M and above.
H=${0:a:h}; cd $H
P=/private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels
C="PROBE_COARSE=climb PROBE_BASIS=raw PROBE_ORIGIN=mean PROBE_SAME_PAIRS=1"
B="base:OL|PROBE_COARSE=climb;cand:OL|$C"
N=akm_sorting1e4_near_shared_year; I=akm_sorting1e4_independent; M=akm_mobility0.001_near_shared_year
# Q1 + Q2 rule on the sorted near-shared cell
python3 tools/bench.py sorted 5 3 "$B" $P/${N}_250k.npz $P/${N}_1000k.npz $P/${N}_4000k.npz $P/${N}_10000k.npz
# promises
python3 tools/bench.py promise 5 3 "$B" $P/${I}_250k.npz $P/${I}_1000k.npz $P/akm_sorting1e4_intercepts_1000k.npz $P/akm_mobility1.0_near_shared_year_1000k.npz $P/${M}_250k.npz $P/${M}_1000k.npz $P/${M}_4000k.npz $P/${M}_10000k.npz
# Q3: aggregation on top
python3 tools/bench.py agg 5 3 "base:OL|PROBE_COARSE=climb;cand:OL|PROBE_COARSE=climb PROBE_SPACE=agg PROBE_SA_THETA=0.01;cand:OL|$C PROBE_SPACE=agg PROBE_SA_THETA=0.01" $P/${N}_250k.npz $P/${N}_1000k.npz $P/${N}_4000k.npz
echo BENCH_DONE
