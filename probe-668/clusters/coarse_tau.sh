#!/bin/sh
# The coarse arm with all window eigenvectors below CTAU (no per-window cap), exact coarse factor.
# usage: coarse_tau.sh <log> <tau list> <panel>...
B=/Users/kristof/Projects/within-668-spike/prototypes/patch-coarse/target/release/clusters
D=/Users/kristof/Projects/within-668-data/topo
L=$1; TAUS=$2; shift 2
for pn in "$@"; do for t in $TAUS; do
  CM=32 CTAU=$t ARMS=coarse $B $D/$pn >> $L 2>&1
done; done
