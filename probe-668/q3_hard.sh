#!/bin/zsh
# #668 Q3 / C1: the 37 hard-case columns (20k rows), candidate (islands whole, windows τ 0.1) and
# Schwarz alone, in within's LSMR.
HD=/private/tmp/claude-501/s/308351830966/scratchpad/hard
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q3_hard.log
: > $OUT
for p in $HD/*; do
  for arm in cand:patch schwarz:none; do
    echo "##### ${p:t} ${arm%%:*}" >> $OUT
    WLSMR=1 COARSE=${arm##*:} CONDTAU=-1 TAU=0.1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 FILLSPLIT=1 \
      ONE=schwarz MIX=0 $BIN $p 2>&1 | grep -E "^RESULT|panicked|error|within-lsmr" | head -3 >> $OUT
  done
done
echo DONE >> $OUT
