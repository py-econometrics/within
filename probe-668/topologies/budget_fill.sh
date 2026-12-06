#!/bin/bash
# #668 budget question, fill: the all-modes-scored construction (CONDTAU 1e9, ISLANDSCORE=1, hubs over 8x
# forced) at fill budgets 0.1 / 0.3 / 1 / 3 / none (1e9), on the 27 climbing panels, one build each,
# stopped after S0's factor. Deterministic counts (kept columns, fill) plus the factor's lap time.
S=/private/tmp/claude-501/s/336506033833/scratchpad
D=$S/main-spike/probe-668/topologies
BIN=$S/main-spike/prototypes/patch-coarse/target/release/generic
OUT=$D/budget_fill.tsv
UP="h05 h08 h11 h17 h20 h21 h22 h23 h24 h25 h27 h30 t00 t03 t04 t11 t13 t16 t19 t21 t22 t23 t24 t25 t26 t29 t30"
COMMON="WLSMR=1 COARSE=patch LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=levels PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 HUBRULE=forced CONDTAU=1e9 ISLANDSCORE=1 STOPAFTERS0=1"
printf "id\tbudget\tfill\tkept\tof\tnnzZ\tfactor_s\tpeak_gb\n" > "$OUT"
for id in $UP; do
  for b in 0.1 0.3 1 3 1e9; do
    r=$(env $COMMON FILLBUDGET=$b "$BIN" "$S/topo/${id}_1000000" 2>&1 | awk '
      /FILLBUDGET target/{k=$0; sub(/.*kept /,"",k); split(k,a," "); kept=a[1]; of=a[3]; sub(/;.*/,"",of)}
      /\] Z, SZ:/{z=$0; sub(/.*nnz\(Z\) /,"",z); sub(/,.*/,"",z)}
      /\] LDLᵀ of S₀/{t=$0; sub(/^ *\[ */,"",t); sub(/s,.*/,"",t); p=$0; sub(/.*peak +/,"",p); sub(/ GB.*/,"",p)}
      /^S0FILLOBS/{x=$2}
      END{printf "%s\t%s\t%s\t%s\t%s\t%s", x, kept, of, z, t, p}')
    printf "%s\t%s\t%s\n" "$id" "$b" "$r" >> "$OUT"
  done
done
echo DONE >> "$OUT"
