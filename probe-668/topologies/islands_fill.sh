#!/bin/bash
# #668 island question, fill: three island arms on the 27 panels that climb (ski rental + stale,
# C = 2 x Schwarz build), one build each, stopped after S0's factor (fast probe). Hubs fixed: every
# candidate over 8x mean reach. Fill budget 0.30 over the scored columns.
#   whole   islands' whole range, forced (today)
#   slow    islands' own local test at CONDTAU 3e-2 (modes below 3e-2 x thetamax), forced
#   scored  the same modes, ranked into the budget with the windows (ISLANDSCORE=1)
S=/private/tmp/claude-501/s/336506033833/scratchpad
D=$S/main-spike/probe-668/topologies
BIN=$S/main-spike/prototypes/patch-coarse/target/release/generic
OUT=$D/islands_fill.tsv
UP="h05 h08 h11 h17 h20 h21 h22 h23 h24 h25 h27 h30 t00 t03 t04 t11 t13 t16 t19 t21 t22 t23 t24 t25 t26 t29 t30"
COMMON="WLSMR=1 COARSE=patch LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=levels PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 HUBRULE=forced FILLBUDGET=0.30 STOPAFTERS0=1"
printf "id\tarm\tfill\twindows_kept\tforced_kept\tkept_total\tsecs\n" > "$OUT"
for id in $UP; do
  for arm in whole slow scored; do
    case $arm in
      whole) X="CONDTAU=-1" ;;
      slow) X="CONDTAU=3e-2" ;;
      scored) X="CONDTAU=3e-2 ISLANDSCORE=1" ;;
    esac
    t0=$SECONDS
    r=$(env $COMMON $X "$BIN" "$S/topo/${id}_1000000" 2>&1 | awk '
      /FILLBUDGET target/{w=$0; sub(/.*windows \(/,"",w); sub(/\).*/,"",w); sub(/, /,"/",w);
                          f=$0; sub(/.*forced \(/,"",f); sub(/\).*/,"",f); sub(/, /,"/",f);
                          k=$0; sub(/.*kept /,"",k); sub(/;.*/,"",k)}
      /^S0FILLOBS/{x=$2}
      END{printf "%s\t%s\t%s\t%s", x, w, f, k}')
    printf "%s\t%s\t%s\t%s\n" "$id" "$arm" "$r" "$((SECONDS - t0))" >> "$OUT"
  done
done
echo DONE >> "$OUT"
