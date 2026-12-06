#!/bin/bash
# #668 island question: every island mode a candidate (CONDTAU 1e9), ranked by θ/θmax into the fill budget with the windows (ISLANDSCORE=1).
# (within's Schwarz under the coarse space, coarse from the start), on the 27 climbing panels.
# Hubs: every candidate over 8x mean reach; fill budget 0.30 over the windows. Cap 5000 iterations.
S=/private/tmp/claude-501/s/336506033833/scratchpad
D=$S/main-spike/probe-668/topologies
BIN=$S/main-spike/prototypes/patch-coarse/target/release/generic
OUT=$D/islands_its_scored.tsv
UP="h05 h08 h11 h17 h20 h21 h22 h23 h24 h25 h27 h30 t00 t03 t04 t11 t13 t16 t19 t21 t22 t23 t24 t25 t26 t29 t30"
COMMON="WLSMR=1 COARSE=patch LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=schwarz PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 HUBRULE=forced FILLBUDGET=0.30 MAXIT=5000"
printf "id\tarm\tits\tfill\tcoarse_build_s\tsolve_s\tschwarz_build_s\tpeak_gb\tload1\n" > "$OUT"
for id in $UP; do
  for arm in allscored; do
    X="CONDTAU=1e9 ISLANDSCORE=1"
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    r=$(env $COMMON $X "$BIN" "$S/topo/${id}_1000000" 2>&1 | awk '
      /within schwarz build$/{w=$0; sub(/^ *\[ */,"",w); sub(/s,.*/,"",w)}
      /^S0FILLOBS/{x=$2}
      /^BUILD total/{b=$3; sub(/s/,"",b)}
      /^RESULT/{it=$0; sub(/.*within-lsmr /,"",it); sub(/ its.*/,"",it); if ($0 ~ /MaxIter|stop Max/) it=">=" it;
                so=$0; sub(/.*\(solve /,"",so); sub(/s\).*/,"",so); pk=$0; sub(/.*peak /,"",pk); sub(/ GB.*/,"",pk)}
      /panicked/{it="PANIC"}
      END{printf "%s\t%s\t%s\t%s\t%s\t%s", it, x, b, so, w, pk}')
    printf "%s\t%s\t%s\t%s\n" "$id" "$arm" "$r" "$l" >> "$OUT"
  done
done
echo DONE >> "$OUT"
