#!/bin/bash
# Pair source with the exact screen, 16M, exact factor of the small matrix.
BIN=prototypes/patch-coarse/target-b/release/clusters
D=/Users/kristof/Projects/within-668-data/topo
run() { # panel tau
  echo "RUN $1 tau=$2 CDEG=0 screen"; echo "LOAD $(sysctl -n vm.loadavg)"
  APAIR=$2 CM=32 ARMS=coarse CDEG=0 $BIN $D/$1 2>&1 | grep -E "^PANEL|^SWEEP|^APAIR|^COARSE|^RESULT|panick|Error"
}
for p in h30 t21 t22 h25; do run ${p}_16000000 0.3; done
for p in h30 t21 t22 h25; do run ${p}_16000000 0.1; done
