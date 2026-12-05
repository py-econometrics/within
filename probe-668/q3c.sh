#!/bin/zsh
# #668 Q3, where mobility 0.05's iterations grow (1M 36 → 4M 98): island cap, hub threshold, strength,
# and the spectrum of the preconditioned operator. Windows τ 1e-2 (flat fill), within's LSMR, one run.
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q3c.log
: > $OUT
run() { # cell n label envs...
  local c=$1 n=$2 l=$3; shift 3
  echo "##### ${c}_$n $l" >> $OUT
  env WLSMR=1 COARSE=patch CONDTAU=-1 TAU=1e-2 MAXHUB=1024 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 FILLSPLIT=1 \
    ONE=schwarz MIX=0 "$@" $BIN $PD/${c}_$n 2>&1 \
    | grep -E "hubs [0-9]|global columns|local spectral test|Z, SZ|Ritz|κ|kappa|θ\*|^RESULT|panicked|error" >> $OUT
}
for c in m05_ns m05_et; do
  for n in 1000000 4000000; do
    run $c $n base
    run $c $n cap256 CAP=256
    run $c $n cap1024 CAP=1024
    run $c $n hubf4 HUBF=4
    run $c $n hubf16 HUBF=16
    run $c $n theta0.25 THETA=0.25
  done
done
for n in 1000000 4000000; do run m05_ns $n kappa KAPPA=300; done
echo DONE >> $OUT
