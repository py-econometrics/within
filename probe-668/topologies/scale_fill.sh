#!/bin/bash
# #668 budget at scale, fill: one build per panel and size (1M, 4M, 16M), stopped after S0's factor, the
# kept set and symbolic fill at budgets 0.1 / 0.3 / 1 / 3 read from the same ranking (FILLCURVE), with the
# forced columns' own fill and the hub count. Build at 0.3 (cheap factor). Deterministic counts.
S=/private/tmp/claude-501/s/336506033833/scratchpad
D=$S/main-spike/probe-668/topologies
BIN=$S/main-spike/prototypes/patch-coarse/target/release/generic
OUT=$D/scale_fill.tsv
UP="h05 h08 h11 h17 h20 h21 h22 h23 h24 h25 h27 h30 t00 t03 t04 t11 t13 t16 t19 t21 t22 t23 t24 t25 t26 t29 t30"
COMMON="WLSMR=1 COARSE=patch LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=levels PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 HUBRULE=forced CONDTAU=1e9 ISLANDSCORE=1 STOPAFTERS0=1 FILLBUDGET=0.3 FILLCURVE=0.1,0.3,1,3"
printf "id\tn\thub_levels\tforced\tforced_fill\tcand\tcand_fill\tk01\tf01\tk03\tf03\tk1\tf1\tk3\tf3\tw03\tw1\tprobe_s\n" > "$OUT"
for n in 1000000 4000000 16000000; do
  for id in $UP; do
    t0=$SECONDS
    r=$(env $COMMON "$BIN" "$S/topo/${id}_$n" 2>&1 | awk '
      /\] hubs [0-9]/{h=$0; sub(/.*\] hubs /,"",h); sub(/ .*/,"",h)}
      /^FILLCURVE forced/{fo=$3; ff=$5; sub(/\/obs.*/,"",ff); ca=$8; cf=$10; sub(/\/obs.*/,"",cf)}
      /^FILLCURVE budget/{k[$3]=$5; f[$3]=$11; sub(/\/obs/,"",f[$3]); w[$3]=$7}
      END{printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s", h, fo, ff, ca, cf, k["0.1"], f["0.1"], k["0.3"], f["0.3"], k["1"], f["1"], k["3"], f["3"], w["0.3"], w["1"]}')
    printf "%s\t%s\t%s\t%s\n" "$id" "$n" "$r" "$((SECONDS - t0))" >> "$OUT"
  done
done
echo DONE >> "$OUT"
