#!/bin/bash
# Schwarz alone against sweep + window-pair coarse space (cut 0.3, exact factor), same process.
BIN=prototypes/patch-coarse/target-b/release/clusters
D=/Users/kristof/Projects/within-668-data/topo
F="^PANEL|^SWEEP|^APAIR|^COARSE|^RESULT|panick|Error"
both() { # panel reps
  echo "RUN $1 arms=schwarz,clusters,coarse reps=$2"; echo "LOAD $(sysctl -n vm.loadavg)"
  ARMS=schwarz,clusters,coarse REPS=$2 APAIR=0.3 CM=32 CDEG=0 $BIN $D/$1 2>&1 | grep -E "$F"
}
one() { # panel arm
  echo "RUN $1 arms=$2 alone"; echo "LOAD $(sysctl -n vm.loadavg)"
  ARMS=$2 REPS=1 APAIR=0.3 CM=32 CDEG=0 $BIN $D/$1 2>&1 | grep -E "$F"
}
for p in h30 h29 t21 t22 t17 t18 h25 h26; do both ${p}_100000 3; done
for p in h30 h29 t21 t22 t17 t18 h25 h26; do both ${p}_1000000 3; done
for p in h30 t21 t22 h25; do both ${p}_4000000 2; done
for p in h30 t21 t22 h25; do both ${p}_16000000 2; done
for p in h30 t21 t22 h25; do one ${p}_16000000 schwarz; one ${p}_16000000 coarse; done
for p in t30_100000 h22_100000 t30_1000000 h22_1000000 t30_4000000 h22_4000000; do one $p coarse; done
