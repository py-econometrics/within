#!/bin/zsh
# #668 Q6: is our window test the natural one, and its fill control? Pencils: ours (window block of S
# against within's Schwarz cut to the window, score θ/θmax) and GenEO / Al Daas–Jolivet–Scott (score
# μ = 1/λ of D S D v = λ C̃ v). Selection: fixed τ, or a global budget of window columns per
# observation (all windows' candidates ranked together; τ* reported). Budgets: ours at τ 1e-2 on 1M.
zmodload zsh/mathfunc
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q6.log
: > $OUT
run() { # panel tag maxhub envs...
  local p=$1 tag=$2 h=$3; shift 3
  echo "##### $tag" >> $OUT
  env WLSMR=1 COARSE=patch CONDTAU=-1 TAU=1e-2 MAXHUB=$h LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 FILLSPLIT=1 \
    ONE=schwarz MIX=0 "$@" $BIN $p 2>&1 \
    | grep -E "GENEO|SELECT|FILLSPLIT|LDLᵀ of S₀|^RESULT|panicked|error" | grep -v HEAP >> $OUT
}
panel() { if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi }
typeset -A B
B[m05_ns]=4.17e-4
B[m05_et]=2.21e-4
for n in 1000000 4000000 16000000; do
  h=$(( int(ceil(sqrt(n) / 4.0)) ))
  for c in m05_ns m05_et; do
    p=$(panel $c $n)
    run $p "${c}_$n ours_tau1e-2" $h PENCIL=ours TAU=1e-2
    run $p "${c}_$n ours_budget" $h PENCIL=ours BUDGET=$B[$c]
    run $p "${c}_$n geneo_budget" $h PENCIL=geneo BUDGET=$B[$c]
    [[ $n != 16000000 ]] && run $p "${c}_$n geneo_tau1e-2" $h PENCIL=geneo TAU=1e-2
  done
done
echo DONE >> $OUT
