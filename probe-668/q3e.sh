#!/bin/zsh
# #668 Q3: does ordering the global (hub) columns last in S₀'s factor keep the fill flat where AMD's
# free order grows it (mobility 0.05 ns, 32M: 0.48 values/obs)? Flat-fill candidate, hub cap ⌈√n/4⌉.
zmodload zsh/mathfunc
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q3e.log
: > $OUT
panel() { if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi }
for n in 1000000 4000000 16000000 32000000; do
  h=$(( int(ceil(sqrt(n) / 4.0)) ))
  for c in m05_ns m05_et m001_ns s1e4_ns; do
    [[ $n == 32000000 && $c == s1e4_* ]] && continue
    p=$(panel $c $n)
    echo "##### ${p:t} borderlast" >> $OUT
    env BORDERLAST=1 WLSMR=1 COARSE=patch CONDTAU=-1 TAU=1e-2 MAXHUB=$h LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 \
      FILLSPLIT=1 ONE=schwarz MIX=0 /usr/bin/time -l $BIN $p 2>&1 \
      | grep -E "hubs [0-9]|FILLSPLIT|LDLᵀ of S₀|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
  done
done
echo DONE >> $OUT
