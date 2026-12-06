#!/bin/bash
# #668 budget question, iterations: within's LSMR on Schwarz + the all-modes-scored coarse space, at the
# budgets whose kept set differs from 0.30 (budget_fill.tsv): 0.1 on 16 panels, 1 on 10, none (1e9) on 3.
# 0.30 is islands_its_scored.tsv. One run each; times are the run's own (load logged).
S=/private/tmp/claude-501/s/336506033833/scratchpad
D=$S/main-spike/probe-668/topologies
BIN=$S/main-spike/prototypes/patch-coarse/target/release/generic
OUT=$D/budget_its.tsv
COMMON="WLSMR=1 COARSE=patch LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=schwarz PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 HUBRULE=forced CONDTAU=1e9 ISLANDSCORE=1 MAXIT=5000"
CELLS="1:h20 1:h22 1:h27 1:h30 1:t00 1:t03 1:t16 1:t24 1:t26 1:t30 1e9:h27 1e9:t26 1e9:t30
0.1:h20 0.1:h21 0.1:h22 0.1:h24 0.1:h25 0.1:h27 0.1:h30 0.1:t00 0.1:t03 0.1:t16 0.1:t21 0.1:t22 0.1:t24 0.1:t25 0.1:t26 0.1:t30"
printf "id\tbudget\tits\tfill\tcoarse_build_s\tsolve_s\tschwarz_build_s\tpeak_gb\tload1\n" > "$OUT"
for c in $CELLS; do
  b=${c%%:*}; id=${c#*:}
  l=$(sysctl -n vm.loadavg | awk '{print $2}')
  r=$(env $COMMON FILLBUDGET=$b "$BIN" "$S/topo/${id}_1000000" 2>&1 | awk '
    /within schwarz build$/{w=$0; sub(/^ *\[ */,"",w); sub(/s,.*/,"",w)}
    /^S0FILLOBS/{x=$2}
    /^BUILD total/{bt=$3; sub(/s/,"",bt)}
    /^RESULT/{it=$0; sub(/.*within-lsmr /,"",it); sub(/ its.*/,"",it); if ($0 ~ /MaxIter|stop Max/) it=">=" it;
              so=$0; sub(/.*\(solve /,"",so); sub(/s\).*/,"",so); pk=$0; sub(/.*peak /,"",pk); sub(/ GB.*/,"",pk)}
    /panicked/{it="PANIC"}
    END{printf "%s\t%s\t%s\t%s\t%s\t%s", it, x, bt, so, w, pk}')
  printf "%s\t%s\t%s\t%s\n" "$id" "$b" "$r" "$l" >> "$OUT"
done
echo DONE >> "$OUT"
