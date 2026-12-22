#!/bin/zsh
# The patch space alone: weighted ladders, then past 4M (16M on six cells, 32M on the mobility
# cells). Per-column live rule, the spike with weights (spike_weights.patch).
# Usage: [ONE=levels] drive_patch.sh <spike worktree> <panel dir>
# ONE=schwarz (default) writes spike_patch.log; ONE=levels writes spike_levels.log. Harness
# references (COARSE=none, same ONE) were run by hand on the cells the patch counts leave
# polylog: spike_jacobi_ref.log.
D=${0:A:h}
WT=$1; SP=$2
BIN=$WT/prototypes/patch-coarse/target/release/generic
ONE=${ONE:-schwarz}
[[ $ONE == levels ]] && OUT=$D/spike_levels.log || OUT=$D/spike_patch.log
cd /Users/kristof/Projects/within
cell() {  # design spec n name [wlaw] [maxit]
  local P=$SP/$4
  if [[ ! -f $P/resp.f64 ]]; then
    if [[ -n ${5:-} ]]; then WLAW=$5 pixi run python $D/dump_spike.py $1 $2 $3 $P
    else pixi run python $D/dump_spike.py $1 $2 $3 $P; fi >> $OUT 2>&1
  fi
  echo "##### $4" >> $OUT
  LIVEREL=1e-12 MAXIT=${6:-30000} FILLSPLIT=1 ONE=$ONE COARSE=patch /usr/bin/time -l $BIN $P 2>&1 \
    | grep -E "^\s+\[|^\s+N |weights read|LIVEREL|FILLSPLIT|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
  [[ $3 -ge 16000000 ]] && rm -rf $P
}
CELLS=(mobility=0.001:m001 mobility=0.05:m05 sorting=1e4:s1e4)
SPECS=(near_shared_year:ns experience_tenure:et)
# 1. Weighted, w2 (10^U(-1,1)) at 250k-4M on all six cells.
for n in 250000 1000000 4000000; do
  for c in $CELLS; do for s in $SPECS; do
    cell ${c%%:*} ${s%%:*} $n w2_${c##*:}_${s##*:}_$n w2
  done; done
done
# 2. Weighted, w12 (10^U(-6,6), hard-cases.toml's spread) at 20k-320k, mobility cells.
for n in 20000 80000 320000; do
  for c in mobility=0.001:m001 mobility=0.05:m05; do for s in $SPECS; do
    cell ${c%%:*} ${s%%:*} $n w12_${c##*:}_${s##*:}_$n w12 100000
  done; done
done
# 3. Past 4M: 16M on six cells, 32M on the mobility cells.
for c in $CELLS; do for s in $SPECS; do cell ${c%%:*} ${s%%:*} 16000000 ${c##*:}_${s##*:}_16000000; done; done
for c in mobility=0.001:m001 mobility=0.05:m05; do for s in $SPECS; do cell ${c%%:*} ${s%%:*} 32000000 ${c##*:}_${s##*:}_32000000; done; done
echo DONE >> $OUT
