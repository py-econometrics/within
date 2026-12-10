#!/bin/zsh
# #668 step 4: work ratio of within's Schwarz against Schwarz + cluster sweep, in within's LSMR.
# usage: run.sh <log> <size>... ; panels: experience/tenure at mobility 0.05 (PANELS overrides).
D=/Users/kristof/Projects/within-668-data/topo
BIN=/Users/kristof/Projects/within-668-spike/prototypes/patch-coarse/target/release/clusters
OUT=$1; shift
: > $OUT
for sz in "$@"; do
  for id in ${=PANELS:-h30 h29 t21 t22 t17 t18 h25 h26}; do
    [ -d $D/${id}_$sz ] || continue
    echo "LOAD ${id}_$sz $(uptime | sed 's/.*load averages: //')" >> $OUT
    ARMS=${ARMS:-within,schwarz,clusters} REPS=${REPS:-3} $BIN $D/${id}_$sz >> $OUT 2>&1
  done
done
echo DONE >> $OUT
