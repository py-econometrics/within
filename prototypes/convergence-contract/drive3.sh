#!/bin/zsh
# The default Adaptive ladder on the hard cells, and Jacobi at 3M for the patch spike's et ladder.
D=${0:A:h}
cd /Users/kristof/Projects/within
OUT=$D/results3.jsonl
run() {
  local log=$D/time3.$$.txt
  /usr/bin/time -l pixi run python $D/run_one.py "$@" 2>$log | tee -a $OUT
  echo "{\"peak_rss\": $(awk '/maximum resident set size/{print $1}' $log), \"args\": \"$*\"}" >> $OUT
}
for n in 250000 1000000 4000000; do
  for design in mobility=0.001 mobility=0.05 sorting=1e4; do run $design near_shared_year $n Adaptive 1e-8 30000; done
done
run mobility=0.05 experience_tenure 3000000 Diagonal 1e-8 30000
echo DONE >> $OUT
