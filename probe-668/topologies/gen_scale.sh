#!/bin/bash
# Generate the 27 climbing panels at 4M and 16M rows, 3 at a time.
S=/private/tmp/claude-501/s/336506033833/scratchpad
UP="h05 h08 h11 h17 h20 h21 h22 h23 h24 h25 h27 h30 t00 t03 t04 t11 t13 t16 t19 t21 t22 t23 t24 t25 t26 t29 t30"
for n in 4000000 16000000; do for id in $UP; do [ -f $S/topo/${id}_$n/meta.txt ] || echo "$id $n"; done; done |
  xargs -P 3 -n 2 bash -c '/Users/kristof/Projects/within/.pixi/envs/default/bin/python -I '$S'/main-spike/probe-668/topologies/gen_topologies.py gen $0 $1 '$S'/topo/$0_$1 >/dev/null 2>&1 || echo FAIL $0 $1'
ls -d $S/topo/*_4000000 $S/topo/*_16000000 | wc -l; du -sh $S/topo
