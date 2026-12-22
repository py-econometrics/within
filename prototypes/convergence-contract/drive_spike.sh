#!/bin/zsh
# The patch spike (proto/patch-coarse-space, generic binary, its newest configuration
# FILLSPLIT=1 ONE=schwarz COARSE=patch) on the campaign's cells, plus its own baselines:
# COARSE=none with ONE=schwarz (one-level Schwarz in the spike's LSMR).
# Usage: drive_spike.sh <spike worktree> <panel dir> <out log>
WT=$1; P=$2; OUT=$3
BIN=$WT/prototypes/patch-coarse/target/release/generic
D=${0:A:h}
cd /Users/kristof/Projects/within
dump() {
  [[ -f $P/$4/resp.f64 ]] && return
  if [[ -n ${5:-} ]]; then EPS=$5 pixi run python $D/dump_spike.py $1 $2 $3 $P/$4
  else pixi run python $D/dump_spike.py $1 $2 $3 $P/$4; fi >> $OUT 2>&1
}
run() {  # panel, coarse
  echo "##### $1 COARSE=$2" >> $OUT
  MAXIT=30000 FILLSPLIT=1 ONE=schwarz COARSE=$2 /usr/bin/time -l $BIN $P/$1 2>&1 \
    | grep -E "^\s+\[.*(LDL|Z, SZ|S₀)|^\s+N |FILLSPLIT|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
}
for n in 250000 1000000 4000000; do
  for c in mobility=0.001:m001 mobility=0.05:m05 sorting=1e4:s1e4; do
    for s in near_shared_year:ns experience_tenure:et; do
      dump ${c%%:*} ${s%%:*} $n ${c##*:}_${s##*:}_$n
      run ${c##*:}_${s##*:}_$n patch
    done
  done
done
for e in 1e-1 1e-2 1e-4 1e-5 1e-6; do
  dump mobility=0.05 near_shared_year 250000 m05_ns_250000_eps$e $e
  run m05_ns_250000_eps$e patch
done
# One-level Schwarz in the spike's own LSMR, for the harness factor.
for p in m001_ns_1000000 m05_ns_1000000 s1e4_ns_1000000; do run $p none; done
echo DONE >> $OUT
