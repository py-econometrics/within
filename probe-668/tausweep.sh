#!/bin/zsh
# #668 Q1 screen: one τ for islands (CONDTAU) and windows (TAU), the spike on main's Schwarz, 1M.
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/tausweep.log
: > $OUT
run() { # cell condtau tau
  echo "##### $1 condtau $2 tau $3" >> $OUT
  CONDTAU=$2 TAU=$3 LOCALMIX=1 LIVEREL=1e-12 MAXIT=30000 FILLSPLIT=1 ONE=schwarz MIX=0 COARSE=patch \
    /usr/bin/time -l $BIN $PD/$1_1000000 2>&1 \
    | grep -E "within schwarz build|global columns|local spectral test|LDLᵀ of S₀|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
}
for c in m001_ns m001_et m05_ns m05_et s1e4_ns; do
  # islands alone swept, windows at their default τ = 1e-2
  for ct in -1 1e30 1 0.3 0.1 0.03 0.01 0.003 0.001; do run $c $ct 1e-2; done
done
for c in m05_ns m05_et; do
  # one τ for both
  for t in 0.3 0.1 0.03 0.003 0.001; do run $c $t $t; done
done
echo DONE >> $OUT
