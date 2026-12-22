#!/bin/zsh
D=${0:A:h}
cd /Users/kristof/Projects/within
OUT=$D/results2.jsonl
run() {
  local log=$D/time2.$$.txt
  /usr/bin/time -l pixi run python $D/run_one.py "$@" 2>$log | tee -a $OUT
  echo "{\"peak_rss\": $(awk '/maximum resident set size/{print $1}' $log), \"args\": \"$*\", \"eps\": \"${EPS:-}\"}" >> $OUT
}
for p in Diagonal Additive Coarse; do run mobility=0.05 near_shared_year 50000 $p 1e-8 30000; done
for n in 250000 1000000 4000000; do
  for design in mobility=0.001 mobility=0.05; do
    for p in Diagonal Additive Coarse; do run $design experience_tenure $n $p 1e-8 30000; done
  done
done
for e in 1e-1 1e-2 1e-4 1e-5 1e-6; do
  for p in Diagonal Additive Coarse; do EPS=$e run mobility=0.05 near_shared_year 250000 $p 1e-8 30000; done
done
echo DONE >> $OUT
