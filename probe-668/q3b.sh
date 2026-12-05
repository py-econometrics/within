#!/bin/zsh
# #668 Q3, diagnosis of the break at 16M–32M: window τ and hub cap, within's LSMR, one run each.
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q3b.log
: > $OUT
run() { # panel label tau maxhub
  echo "##### ${1:t} $2" >> $OUT
  WLSMR=1 COARSE=patch CONDTAU=-1 TAU=$3 MAXHUB=$4 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 FILLSPLIT=1 \
    ONE=schwarz MIX=0 /usr/bin/time -l $BIN $1 2>&1 \
    | grep -E "within schwarz build|^HEAP (spike system|solve)|hubs [0-9]|windows: |local spectral test|global columns|Z, SZ|FILLSPLIT|LDLᵀ of S₀|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
}
for n in 16000000 32000000; do
  for c in m05_ns m05_et; do
    run $QD/${c}_$n tau1e-2 1e-2 256
    run $QD/${c}_$n tau0.03 0.03 256
    run $QD/${c}_$n hub1024 0.1 1024
    run $QD/${c}_$n hub4096 0.1 4096
    run $QD/${c}_$n hub4096_tau1e-2 1e-2 4096
  done
done
for c in m001_ns m001_et; do
  run $QD/${c}_32000000 hub1024 0.1 1024
  run $QD/${c}_32000000 hub4096 0.1 4096
done
echo DONE >> $OUT
