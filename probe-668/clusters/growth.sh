#!/bin/zsh
D=/Users/kristof/Projects/within-668-data/topo
BIN=/Users/kristof/Projects/within-668-spike/prototypes/patch-coarse/target/release/clusters
S=/private/tmp/claude-501/s/437700505245/scratchpad
diag() { # panel arms
  echo "LOAD $1 $(uptime | sed 's/.*load averages: //')" >> $S/diag.log
  DIAG=1 ARMS=$2 $BIN $D/$1 >> $S/diag.log 2>&1
}
seeds() { # panel
  for k in 1 2 3 4 5; do
    echo "LOAD $1 seedmix=$k $(uptime | sed 's/.*load averages: //')" >> $S/seeds.log
    SEEDMIX=$k ARMS=clusters REPS=1 $BIN $D/$1 2>&1 | grep -v "^PANEL" >> $S/seeds.log
  done
}
: > $S/diag.log; : > $S/seeds.log
diag h30_100000 schwarz,clusters; diag t30_100000 schwarz,clusters
diag h30_1000000 schwarz,clusters; diag h30_4000000 schwarz,clusters; diag h30_16000000 schwarz,clusters
diag t30_1000000 clusters
for p in h30_100000 h30_1000000 h30_4000000 h30_16000000 t30_100000 t30_1000000; do seeds $p; done
diag t30_4000000 clusters
seeds t30_4000000
echo DONE >> $S/seeds.log
