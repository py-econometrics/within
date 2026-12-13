#!/bin/zsh
D=/Users/kristof/Projects/within-668-data/topo
BIN=/Users/kristof/Projects/within-668-spike/prototypes/patch-coarse/target/release/clusters
S=/private/tmp/claude-501/s/437700505245/scratchpad
until grep -q DONE $S/seeds.log; do sleep 20; done
: > $S/add_big.log
for p in h30_1000000 t21_1000000 t22_1000000 t30_1000000 h30_4000000 t21_4000000 t22_4000000 h30_16000000; do
  for th in 1 auto; do
    echo "LOAD $p theta=$th $(uptime | sed 's/.*load averages: //')" >> $S/add_big.log
    THETA=$th ARMS=within,additive,clusters REPS=1 $BIN $D/$p 2>&1 | grep -v "^PANEL" >> $S/add_big.log
  done
done
echo DONE >> $S/add_big.log
