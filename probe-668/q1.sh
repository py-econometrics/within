#!/bin/zsh
# #668 Q1: the τ trade in within's own LSMR (WLSMR=1: schwarz_precond::mlsmr, certified stop, tol 1e-8),
# the spike on main's Schwarz (LOCALMIX=1), 1M, 5 interleaved rounds.
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q1.log
: > $OUT
# arm: COARSE CONDTAU TAU
ARMS=(schwarz:none:-1:1e-2 full:patch:-1:1e-2 isl0.1:patch:0.1:1e-2 one0.1:patch:0.1:0.1 one0.03:patch:0.03:0.03 one0.01:patch:0.01:0.01 full_win0.1:patch:-1:0.1)
for round in 1 2 3 4 5; do
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
    for a in $ARMS; do
      parts=(${(s/:/)a})
      echo "##### $c ${parts[1]} round $round" >> $OUT
      WLSMR=1 COARSE=${parts[2]} CONDTAU=${parts[3]} TAU=${parts[4]} LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 \
        FILLSPLIT=1 ONE=schwarz MIX=0 /usr/bin/time -l $BIN $PD/${c}_1000000 2>&1 \
        | grep -E "within schwarz build|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
    done
  done
done
echo DONE >> $OUT
