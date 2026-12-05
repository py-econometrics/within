#!/bin/zsh
# #668 Q3: defaults over the size ladder, within's LSMR. Candidate: islands whole, windows τ 0.1,
# island cap 64, hub cap 256 (HUBF 8). Arms: cand (3 rounds per size), tau0.03 (1 run), and at 32M
# the hub cap at 1024 and 4096 (1 run). Weighted (w2) cells to 4M with cand (1 run).
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=/private/tmp/claude-501/s/336506033833/scratchpad/q3panels
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q3.log
: > $OUT
run() { # panel_path label tau maxhub
  echo "##### ${1:t} $2" >> $OUT
  WLSMR=1 COARSE=patch CONDTAU=-1 TAU=$3 MAXHUB=$4 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 FILLSPLIT=1 \
    ONE=schwarz MIX=0 /usr/bin/time -l $BIN $1 2>&1 \
    | grep -E "within schwarz build|^HEAP (spike system|solve)|hubs [0-9]|LDLᵀ of S₀|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
}
panel() { # cell n
  if [[ -d $PD/$1_$2 ]]; then echo $PD/$1_$2; else echo $QD/$1_$2; fi
}
CELLS=(m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et)
for round in 1 2 3; do
  for n in 250000 1000000 4000000 16000000 32000000; do
    for c in $CELLS; do
      [[ $n == 32000000 && $c == s1e4_* ]] && continue
      run $(panel $c $n) cand 0.1 256
    done
  done
done
for n in 250000 1000000 4000000 16000000 32000000; do
  for c in $CELLS; do
    [[ $n == 32000000 && $c == s1e4_* ]] && continue
    run $(panel $c $n) tau0.03 0.03 256
  done
done
for c in m001_ns m001_et m05_ns m05_et; do
  for h in 1024 4096; do run $(panel $c 32000000) hub$h 0.1 $h; done
done
for n in 250000 1000000 4000000; do
  for c in $CELLS; do
    [[ -d $PD/w2_${c}_$n ]] && run $PD/w2_${c}_$n cand 0.1 256
  done
done
echo DONE >> $OUT
