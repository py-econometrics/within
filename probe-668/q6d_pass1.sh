#!/bin/zsh
# #668 Q6d pass 1: each hub level's S₀ degree in reach order (all candidates kept), Q3 settings.
cd /private/tmp/claude-501/s/336506033833/scratchpad
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=q3panels; BIN=main-spike/prototypes/patch-coarse/target/release/generic; OUT=q6d/pass1.log
: > $OUT
for n in 4000000 16000000 32000000; do for c in m05_ns m001_ns m05_et s1e4_ns; do
  [[ $n == 32000000 && $c == s1e4_* ]] && continue
  p=$PD/${c}_$n; [ -d $p ] || p=$QD/${c}_$n
  echo "##### ${c}_$n" >> $OUT
  env WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0 TAU=1e-2 MAXHUB=1000000 \
    HUBDEG=q6d/${c}_$n.deg $BIN $p 2>&1 | grep -E 'HUBDEG|LDLᵀ of S₀:|^RESULT' | grep -v HEAP >> $OUT
done; done
echo DONE >> $OUT
