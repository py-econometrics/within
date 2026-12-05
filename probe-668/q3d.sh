#!/bin/zsh
# #668 Q3, flat-fill candidate over the size ladder: islands whole, windows τ 1e-2, island cap 64,
# HUBF 8, hub cap ⌈√n_obs / 4⌉ (dense hub block ≤ n_obs/32 values), within's LSMR, one run each.
# Plus HUBF 16 on the mobility 0.001 and sorted cells (q3c: same iterations on mobility 0.05, fewer columns).
zmodload zsh/mathfunc
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q3d.log
while ! grep -q '^DONE' /private/tmp/claude-501/s/336506033833/scratchpad/q3c.log; do sleep 30; done
: > $OUT
run() { # panel_path label maxhub envs...
  local p=$1 l=$2 h=$3; shift 3
  echo "##### ${p:t} $l" >> $OUT
  env WLSMR=1 COARSE=patch CONDTAU=-1 TAU=1e-2 MAXHUB=$h LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 FILLSPLIT=1 \
    ONE=schwarz MIX=0 "$@" /usr/bin/time -l $BIN $p 2>&1 \
    | grep -E "within schwarz build|^HEAP (spike system|solve)|hubs [0-9]|FILLSPLIT|LDLᵀ of S₀|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
}
panel() { if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi }
for n in 250000 1000000 4000000 16000000 32000000; do
  h=$(( int(ceil(sqrt(n) / 4.0)) ))
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
    [[ $n == 32000000 && $c == s1e4_* ]] && continue
    run $(panel $c $n) flat $h
  done
  for c in m001_ns m001_et s1e4_ns s1e4_et; do
    [[ $n == 32000000 && $c == s1e4_* ]] && continue
    [[ $n == 250000 || $n == 32000000 ]] || continue
    run $(panel $c $n) flat_hubf16 $h HUBF=16
  done
done
echo DONE >> $OUT
