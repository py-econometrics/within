#!/bin/zsh
# #614 memory round: interleaved rotated rounds, 5 below 4M rows and 3 at 4M and above.
H=${0:a:h}; cd $H
P=/private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels
C="PROBE_COARSE=climb PROBE_BASIS=raw PROBE_ORIGIN=mean PROBE_SAME_PAIRS=diag PROBE_RAW_ELIM=0"
N=akm_sorting1e4_near_shared_year; I=akm_sorting1e4_independent; M=akm_mobility0.001_near_shared_year
python3 tools/bench.py sorted2 5 3 "base:OL|PROBE_COARSE=climb;cand:OL|$C" $P/${N}_250k.npz $P/${N}_1000k.npz $P/${N}_4000k.npz $P/${N}_10000k.npz
python3 tools/bench.py promise2 5 3 "base:OL|PROBE_COARSE=climb;cand:OL|PROBE_COARSE=climb;cand:OL|$C" $P/${I}_250k.npz $P/${I}_1000k.npz $P/akm_sorting1e4_intercepts_1000k.npz $P/akm_mobility1.0_near_shared_year_1000k.npz $P/${M}_250k.npz $P/${M}_1000k.npz $P/${M}_4000k.npz $P/${M}_10000k.npz
echo BENCH_DONE
