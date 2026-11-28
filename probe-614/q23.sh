#!/bin/zsh
# #614 questions 2 and 3: one pass each (iterations repeat bit for bit), capped at 3000 iterations
H=${0:a:h}
export PROBE_MAXITER=3000
for size in 250k 1000k; do
  for o in zero mean -2000; do
    for slopes in near_shared_year independent; do
      for k in "PROBE_BASIS=raw" "PROBE_BASIS=raw PROBE_SAME_PAIRS=1"; do
        echo "Q2 $size origin=$o $slopes [$k] $($H/r.sh cand akm_sorting1e4_${slopes}_$size OL PROBE_COARSE=climb PROBE_ORIGIN=$o ${=k} 2>&1 | head -1 | cut -c1-140)"
      done
    done
  done
  for k in "" "PROBE_SPACE=agg PROBE_SA_THETA=0.01" "PROBE_BASIS=raw PROBE_SAME_PAIRS=1 PROBE_SPACE=agg PROBE_SA_THETA=0.01"; do
    echo "Q3 $size [$k] $($H/r.sh cand akm_sorting1e4_near_shared_year_$size OL PROBE_COARSE=climb ${=k} 2>&1 | head -1 | cut -c1-140)"
  done
done
echo Q23_DONE
