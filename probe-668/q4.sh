#!/bin/zsh
# #668 Q4: Schwarz → coarse climb rules. Per run: Schwarz alone (history), each HANDOFF rule
# (Schwarz with the rule, then the coarse map from the iterate), coarse from the start (history).
# Flat-fill candidate (Q3). 250k and 1M with every rule; 4M histories only (replay); 37 hard cases.
zmodload zsh/mathfunc
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
HD=/private/tmp/claude-501/s/308351830966/scratchpad/hard
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
S=/private/tmp/claude-501/s/336506033833/scratchpad
OUT=$S/q4.log
H=$S/q4h
mkdir -p $H
: > $OUT
RULES=stale:4:0.7,stale:8:0.8,stale:16:0.9,stale:32:0.95,rem:10:50,rem:10:100,rem:20:100,rem:20:200
run() { # panel_path tag maxhub handoff_rules
  local p=$1 tag=$2 h=$3 rules=$4
  echo "##### $tag" >> $OUT
  env HIST=$H/$tag ${rules:+HANDOFF=$rules} WLSMR=1 COARSE=patch CONDTAU=-1 TAU=1e-2 MAXHUB=$h LOCALMIX=1 \
    LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0 $BIN $p 2>&1 \
    | grep -E "within schwarz build|^BUILD|^RESULT|^HANDOFF|panicked|error" >> $OUT
}
panel() { if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi }
for p in $HD/*(/); do run $p hard_${p:t} 64 $RULES; done
for n in 250000 1000000; do
  h=$(( int(ceil(sqrt(n) / 4.0)) ))
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do run $(panel $c $n) ${c}_$n $h $RULES; done
done
n=4000000; h=500
for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do run $(panel $c $n) ${c}_$n $h none; done
echo DONE >> $OUT
