#!/bin/zsh
# #668 Q4: coarse from the start, timed alone (q4.log's coarse solve time included the handoffs).
zmodload zsh/mathfunc
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
HD=/private/tmp/claude-501/s/308351830966/scratchpad/hard
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q4c.log
: > $OUT
run() { echo "##### $2" >> $OUT; env WLSMR=1 COARSE=patch CONDTAU=-1 TAU=1e-2 MAXHUB=$3 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0 $BIN $1 2>&1 | grep -E "^RESULT|panicked|error" >> $OUT; }
panel() { if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi }
for p in $HD/*(/); do run $p hard_${p:t} 64; done
for n in 250000 1000000 4000000; do
  h=$(( int(ceil(sqrt(n) / 4.0)) ))
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do run $(panel $c $n) ${c}_$n $h; done
done
echo DONE >> $OUT
