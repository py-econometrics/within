#!/bin/bash
# #668 budget at scale, setup: the full build at budget 0.30 (no probes), Schwarz build and every coarse
# step, per observation, at 1M / 4M / 16M on the 27 climbing panels. Stops after S0's factor would skip
# BUILD, so the solve runs with MAXIT=1 (iterations not used). 3 repeats, sizes interleaved inside each
# panel, each run waits for the 1-minute load below 5 (gives up after 3 h).
S=/private/tmp/claude-501/s/336506033833/scratchpad
D=$S/main-spike/probe-668/topologies
BIN=$S/main-spike/prototypes/patch-coarse/target/release/generic
OUT=$D/scale_setup.tsv
UP="${UP:-h05 h08 h11 h17 h20 h21 h22 h23 h24 h25 h27 h30 t00 t03 t04 t11 t13 t16 t19 t21 t22 t23 t24 t25 t26 t29 t30}"
COMMON="WLSMR=1 COARSE=patch LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=schwarz PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 HUBRULE=forced CONDTAU=1e9 ISLANDSCORE=1 FILLBUDGET=0.30 MAXIT=1"
printf "rep\tid\tn\tfill\tschwarz_build_s\tcoarse_build_s\tsearch_s\tbreakdown\tpeak_gb\tload1\n" > "$OUT"
start=$SECONDS
for rep in 1 2 3; do
  for id in $UP; do
    case $rep in 1) NS="1000000 4000000 16000000";; 2) NS="16000000 1000000 4000000";; 3) NS="4000000 16000000 1000000";; esac
    for n in $NS; do
      while :; do
        l=$(sysctl -n vm.loadavg | awk '{print $2}')
        awk -v l="$l" 'BEGIN{exit !(l < 5)}' && break
        [ $((SECONDS - start)) -gt 10800 ] && { echo "GAVE UP (load)" >> "$OUT"; exit 1; }
        sleep 20
      done
      r=$(env $COMMON "$BIN" "$S/topo/${id}_$n" 2>&1 | awk '
        /within schwarz build$/{w=$0; sub(/^ *\[ */,"",w); sub(/s,.*/,"",w)}
        /^FILLSEARCH/{fs=$2; sub(/s/,"",fs)}
        /^S0FILLOBS/{x=$2}
        /^BUILD total/{bt=$3; sub(/s/,"",bt); br=$0; sub(/.*= /,"",br); sub(/;.*/,"",br); gsub(/ \+ /,",",br); gsub(/ /,"=",br); pk=$0; sub(/.*peak /,"",pk); sub(/ GB.*/,"",pk)}
        END{printf "%s\t%s\t%s\t%s\t%s\t%s", x, w, bt, fs, br, pk}')
      printf "%s\t%s\t%s\t%s\t%s\n" "$rep" "$id" "$n" "$r" "$l" >> "$OUT"
    done
  done
done
echo DONE >> "$OUT"
