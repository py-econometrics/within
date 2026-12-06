#!/bin/bash
# #668 setup at scale, work counters: the coarse build at budget 0.30 (stopped after S0's factor, no
# Schwarz build: ONE=levels, same columns under TMAXFIX + PENCILM=dlevels) on 9 panels at 1M / 4M / 16M.
# Keeps the build's own counter lines (hubs, windows, local test, S·Z per family, Z/SZ, search, S0, fill)
# in scale_counters.log; scale_counters.py tabulates them. Deterministic counts; lap times are one run.
S=/private/tmp/claude-501/s/336506033833/scratchpad
D=$S/main-spike/probe-668/topologies
BIN=$S/main-spike/prototypes/patch-coarse/target/release/generic
OUT=$D/scale_counters.log
UP="${UP:-h20 h22 h24 h27 t00 t03 t24 t26 t30}"
COMMON="WLSMR=1 COARSE=patch LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=levels PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 HUBRULE=forced CONDTAU=1e9 ISLANDSCORE=1 FILLBUDGET=0.30 STOPAFTERS0=1"
: > "$OUT"
for id in $UP; do
  for n in 1000000 4000000 16000000; do
    echo "##### $id $n load $(sysctl -n vm.loadavg | awk '{print $2}')" >> "$OUT"
    env $COMMON "$BIN" "$S/topo/${id}_$n" 2>&1 | grep -v '^HEAP' |
      grep -E '^ +\[|^N |SELECT|S z|columns,|FILLBUDGET|FILLSEARCH|S0FILL' >> "$OUT"
  done
done
echo DONE >> "$OUT"
