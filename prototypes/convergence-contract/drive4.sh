#!/bin/zsh
# Past 4M, weighted panels: the measurements §7 listed as missing.
# Usage: drive4.sh <spike worktree> <spike panel dir>
D=${0:A:h}
WT=$1; SP=$2
BIN=$WT/prototypes/patch-coarse/target/release/generic
cd /Users/kristof/Projects/within
OUT=$D/results4.jsonl
run() {  # [env...] -- run_one args
  local log=$D/time4.$$.txt
  /usr/bin/time -l pixi run python $D/run_one.py "$@" 2>$log | tee -a $OUT
  echo "{\"peak_rss\": $(awk '/maximum resident set size/{print $1}' $log), \"wlaw\": \"${WLAW:-}\", \"args\": \"$*\"}" >> $OUT
}

# 1. Weighted ladders (class H). w2 at 250k-4M; w12 (hard-cases.toml's spread) at 20k-320k.
for n in 250000 1000000 4000000; do
  for c in mobility=0.001 mobility=0.05 sorting=1e4; do
    for p in Diagonal Additive Coarse; do WLAW=w2 run $c near_shared_year $n $p 1e-8 30000; done
  done
done
for n in 20000 80000 320000; do
  for c in mobility=0.001 mobility=0.05; do
    for p in Diagonal Additive Coarse; do WLAW=w12 run $c near_shared_year $n $p 1e-8 100000; done
  done
done

# 2. Past 4M: 16M on the campaign's cells.
N=16000000
for p in Diagonal Additive Coarse Adaptive; do run mobility=0.001 near_shared_year $N $p 1e-8 30000; done
for p in Diagonal Additive Coarse; do run mobility=0.05 near_shared_year $N $p 1e-8 30000; done
for p in Diagonal Additive Coarse; do run sorting=1e4 near_shared_year $N $p 1e-8 30000; done
for p in Diagonal Additive Coarse; do run mobility=0.001 experience_tenure $N $p 1e-8 30000; done
for p in Diagonal Additive Coarse; do run mobility=0.05 experience_tenure $N $p 1e-8 30000; done
run sorting=1e4 intercepts $N Additive 1e-8 30000
run mobility=0.05 intercepts $N Additive 1e-8 30000
for r in 1 2; do  # setup spread at 16M on the sorted cells
  pixi run python $D/run_one.py sorting=1e4 intercepts $N Additive 1e-8 1 2>/dev/null >> $D/setup_rounds.jsonl
  pixi run python $D/run_one.py sorting=1e4 near_shared_year $N Additive 1e-8 1 2>/dev/null >> $D/setup_rounds.jsonl
done

# 3. The patch spike at 16M (per-column live rule).
SOUT=$D/spike_16m.log
for c in mobility=0.001:m001 mobility=0.05:m05 sorting=1e4:s1e4; do
  for s in near_shared_year:ns experience_tenure:et; do
    P=${c##*:}_${s##*:}_$N
    [[ -f $SP/$P/resp.f64 ]] || pixi run python $D/dump_spike.py ${c%%:*} ${s%%:*} $N $SP/$P >> $SOUT 2>&1
    echo "##### $P" >> $SOUT
    LIVEREL=1e-12 MAXIT=30000 FILLSPLIT=1 ONE=schwarz COARSE=patch /usr/bin/time -l $BIN $SP/$P 2>&1 \
      | grep -E "^\s+\[|^\s+N |LIVEREL|FILLSPLIT|^BUILD|^RESULT|maximum resident|panicked|error" >> $SOUT
    rm -rf $SP/$P
  done
done
echo DONE >> $OUT
