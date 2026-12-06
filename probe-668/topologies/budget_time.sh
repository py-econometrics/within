#!/bin/bash
# #668 budget question, time: 0.30 against 1.0 on the 10 panels whose kept set differs. Iterations are
# counted in budget_its.tsv / islands_its_scored.tsv; here only the times: Schwarz build, coarse build,
# seconds per iteration (MAXIT=60), peak. 3 repeats, interleaved, order of the two budgets alternating;
# each run waits until the 1-minute load is below 5 (gives up after 2 h).
S=/private/tmp/claude-501/s/336506033833/scratchpad
D=$S/main-spike/probe-668/topologies
BIN=$S/main-spike/prototypes/patch-coarse/target/release/generic
OUT=$D/budget_time.tsv
COMMON="WLSMR=1 COARSE=patch LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=schwarz PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 HUBRULE=forced CONDTAU=1e9 ISLANDSCORE=1 MAXIT=60"
UP="h20 h22 h27 h30 t00 t03 t16 t24 t26 t30"
printf "rep\tid\tbudget\tits\tschwarz_build_s\tcoarse_build_s\tsolve_s\ts_per_it\tpeak_gb\tload1\n" > "$OUT"
start=$SECONDS
for rep in 1 2 3; do
  for id in $UP; do
    if [ $((rep % 2)) -eq 1 ]; then BS="0.3 1"; else BS="1 0.3"; fi
    for b in $BS; do
      while :; do
        l=$(sysctl -n vm.loadavg | awk '{print $2}')
        awk -v l="$l" 'BEGIN{exit !(l < 5)}' && break
        [ $((SECONDS - start)) -gt 7200 ] && { echo "GAVE UP (load)" >> "$OUT"; exit 1; }
        sleep 20
      done
      r=$(env $COMMON FILLBUDGET=$b "$BIN" "$S/topo/${id}_1000000" 2>&1 | awk '
        /within schwarz build$/{w=$0; sub(/^ *\[ */,"",w); sub(/s,.*/,"",w)}
        /^BUILD total/{bt=$3; sub(/s/,"",bt)}
        /^RESULT/{it=$0; sub(/.*within-lsmr /,"",it); sub(/ its.*/,"",it);
                  so=$0; sub(/.*\(solve /,"",so); sub(/s\).*/,"",so); pk=$0; sub(/.*peak /,"",pk); sub(/ GB.*/,"",pk)}
        END{printf "%s\t%s\t%s\t%s\t%.5f\t%s", it, w, bt, so, so/(it>0?it:1), pk}')
      printf "%s\t%s\t%s\t%s\t%s\n" "$rep" "$id" "$b" "$r" "$l" >> "$OUT"
    done
  done
done
echo DONE >> "$OUT"
