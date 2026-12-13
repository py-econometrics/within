#!/bin/zsh
D=/Users/kristof/Projects/within-668-data/topo
BIN=/Users/kristof/Projects/within-668-spike/prototypes/patch-coarse/target/release/clusters
OUT=$1; : > $OUT
for p in h30_100000 h30_1000000 h30_4000000 h30_16000000 t30_100000 t30_1000000; do
  for part in 4 8 32 64; do
    echo "LOAD $p part=$part $(uptime | sed 's/.*load averages: //')" >> $OUT
    PART=$part ARMS=clusters REPS=1 $BIN $D/$p 2>&1 | grep -v "^PANEL" >> $OUT
  done
done
echo DONE >> $OUT
