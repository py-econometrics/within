#!/bin/zsh
# #668 Q5: does one dial suffice? The windows' τ swept from "no windows" (DROP=patch) to 0.1 on every
# cell at 1M and 4M, with the rest of the Q3 candidate fixed: does τ alone span the trade between
# fill and iterations, monotonically, with the default near the knee on every cell?
zmodload zsh/mathfunc
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q5.log
: > $OUT
run() { # panel tag maxhub envs...
  local p=$1 tag=$2 h=$3; shift 3
  echo "##### $tag" >> $OUT
  env WLSMR=1 COARSE=patch CONDTAU=-1 TAU=1e-2 MAXHUB=$h LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 FILLSPLIT=1 \
    ONE=schwarz MIX=0 "$@" /usr/bin/time -l $BIN $p 2>&1 \
    | grep -E "within schwarz build|local spectral test|FILLSPLIT|LDLᵀ of S₀|^RESULT|maximum resident|panicked|error" >> $OUT
}
panel() { if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi }
for n in 1000000 4000000; do
  h=$(( int(ceil(sqrt(n) / 4.0)) ))
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
    p=$(panel $c $n)
    run $p "${c}_$n nowin" $h DROP=patch
    for t in 3e-3 1e-2 3e-2 1e-1; do run $p "${c}_$n tau$t" $h TAU=$t; done
  done
done
echo DONE >> $OUT
