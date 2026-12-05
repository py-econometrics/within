#!/bin/zsh
# #668 Q6c: hubs by structural role under one fill budget. HUBRULE=sep: a hub whose non-hub neighbours
# span ≥ 2 components of the hub-removed graph is forced (like islands), others dropped; sepb: the
# separators ranked ahead of the windows inside the budget. Windows by θ/θmax. Budget 0.30/obs.
# Waits for q6b (one sweep at a time: 4-thread cap).
while pgrep -f q6b.sh >/dev/null; do sleep 60; done
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
HD=/private/tmp/claude-501/s/308351830966/scratchpad/hard
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q6c.log
: > $OUT
run() { # panel tag envs...
  local p=$1 tag=$2; shift 2
  echo "##### $tag" >> $OUT
  env WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0 PENCIL=ours \
    FILLBUDGET=0.30 TAU=0.3 MAXHUB=1000000 "$@" /usr/bin/time -l $BIN $p 2>&1 \
    | grep -E "HUBRULE|FILLBUDGET|LDLᵀ of S₀|^BUILD|^RESULT|maximum resident|panicked|error" | grep -v HEAP >> $OUT
}
panel() { if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi }
for n in 1000000 4000000; do
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
    for r in sep sepb; do run $(panel $c $n) "${c}_$n $r" HUBRULE=$r; done
  done
done
for p in $HD/*(/); do run $p "hard_${p:t} sep" HUBRULE=sep; done
for n in 16000000 32000000; do
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
    [[ $n == 32000000 && $c == s1e4_* ]] && continue
    for r in sep sepb; do run $(panel $c $n) "${c}_$n $r" HUBRULE=$r; done
  done
done
echo DONE >> $OUT
