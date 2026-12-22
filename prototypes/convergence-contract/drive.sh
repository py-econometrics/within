#!/bin/zsh
# Jacobi and Schwarz (and rigid Coarse) ladders on the hard AKM cells; peak RSS per run.
D=${0:A:h}
cd /Users/kristof/Projects/within
OUT=$D/results.jsonl
run() {
  local log=$D/time.$$.txt
  /usr/bin/time -l pixi run python $D/run_one.py "$@" 2>$log | tee -a $OUT
  echo "{\"peak_rss\": $(awk '/maximum resident set size/{print $1}' $log), \"args\": \"$*\"}" >> $OUT
}
for n in 250000 1000000 4000000; do
  for design in mobility=0.001 mobility=0.05 sorting=1e4; do
    for p in Diagonal Additive Coarse; do
      run $design near_shared_year $n $p 1e-8 30000
    done
  done
  for design in mobility=0.05 sorting=1e4; do
    run $design intercepts $n Additive 1e-8 30000
  done
done
echo DONE >> $OUT
