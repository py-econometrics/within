#!/bin/zsh
# #668 Q6b: one fill budget for the coarse factor, all families ranked by one score (windows θ/θmax,
# hubs by the window test on the hub, islands and rigid always). No hub cap. Budgets 0.15 and 0.30
# values per observation, 1M–32M, against the Q3 defaults (q3d.log). Plus the GenEO column-budget
# arms with the tie fix, and the 37 hard cases at 0.30.
zmodload zsh/mathfunc
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
HD=/private/tmp/claude-501/s/308351830966/scratchpad/hard
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q6b.log
: > $OUT
run() { # panel tag envs...
  local p=$1 tag=$2; shift 2
  echo "##### $tag" >> $OUT
  env WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0 PENCIL=ours "$@" \
    /usr/bin/time -l $BIN $p 2>&1 \
    | grep -E "hubs [0-9]+ \(|FILLBUDGET|SELECT|LDLᵀ of S₀|^BUILD|^RESULT|maximum resident|panicked|error" | grep -v HEAP >> $OUT
}
panel() { if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi }
for p in $HD/*(/); do run $p "hard_${p:t} fb0.30" FILLBUDGET=0.30 TAU=0.3 MAXHUB=1000000; done
for n in 1000000 4000000 16000000 32000000; do
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
    [[ $n == 32000000 && $c == s1e4_* ]] && continue
    for b in 0.30 0.15; do run $(panel $c $n) "${c}_$n fb$b" FILLBUDGET=$b TAU=0.3 MAXHUB=1000000; done
  done
done
typeset -A B
B[m05_ns]=4.17e-4
B[m05_et]=2.21e-4
for n in 1000000 4000000 16000000; do
  h=$(( int(ceil(sqrt(n) / 4.0)) ))
  for c in m05_ns m05_et; do run $(panel $c $n) "${c}_$n geneo_budget_fixed" PENCIL=geneo BUDGET=$B[$c] MAXHUB=$h; done
done
echo DONE >> $OUT
