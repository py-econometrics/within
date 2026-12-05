#!/bin/zsh
# #668 Q3: the 16M and 32M panels (spike format), run_one.py's cases (seed 42).
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
GEN=/Users/kristof/Projects/within/prototypes/convergence-contract/dump_spike.py
LOG=/private/tmp/claude-501/s/336506033833/scratchpad/gen_q3.log
mkdir -p $OUT; : > $LOG
cd /Users/kristof/Projects/within
gen() { # design spec n name
  [[ -f $OUT/$4/resp.f64 ]] && return
  echo "$(date +%T) $4" >> $LOG
  pixi run python $GEN $1 $2 $3 $OUT/$4 >> $LOG 2>&1
}
for c in mobility=0.001:m001 mobility=0.05:m05 sorting=1e4:s1e4; do
  for s in near_shared_year:ns experience_tenure:et; do
    gen ${c%%:*} ${s%%:*} 16000000 ${c##*:}_${s##*:}_16000000
  done
done
for c in mobility=0.001:m001 mobility=0.05:m05; do
  for s in near_shared_year:ns experience_tenure:et; do
    gen ${c%%:*} ${s%%:*} 32000000 ${c##*:}_${s##*:}_32000000
  done
done
echo "$(date +%T) DONE" >> $LOG
