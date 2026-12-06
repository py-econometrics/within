#!/bin/zsh
# Behaviour of each topology panel: Schwarz-alone iterations (within's Schwarz, the spike's LSMR,
# cap 5000), and the structure the coarse space sees from one build stopped after S₀ (fast probe:
# level-block map, θmax fixed at 2, windows against D L⁺ D at τ 3e-2, every hub over 8× mean
# reach, no fill budget): largest component share, hub candidates, windows, island columns, fill.
# The Schwarz run records its residual history (hist/<id>.schwarz: iteration, ‖Aᵀr‖ rel, time) once,
# so stall rules replay on it without new solves.
T=${T:-/private/tmp/claude-501/s/336506033833/scratchpad/topo}
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
D=${0:a:h}; OUT=${OUT:-$D/describe.tsv}; N=${N:-1000000}
echo "id\tobs\tlevels_kept\tlive\tschwarz_its\tcomponents\tlargest_levels\thub_cand\twindows\tisland_cols\trigid\tfill" > $OUT
for id in $(awk '$1 ~ /^[th][0-9]/{print $1}' ${DESIGN:-$D/design.txt}); do
  p=$T/${id}_$N
  a=$(env HIST=$D/hist/$id WLSMR=1 COARSE=none MAXIT=5000 ONE=schwarz MIX=0 $BIN $p 2>&1 | awk '
    /^  N /{o=$2; l=$0; sub(/.*kept /,"",l); sub(/;.*/,"",l); gsub(/ /,"",l); v=$0; sub(/.*live /,"",v)}
    /^RESULT/{it=$0; sub(/.*within-lsmr /,"",it); sub(/ its.*/,"",it); if ($0 ~ /MaxIter|stop Max/) it=">="it}
    END{printf "%s\t%s\t%s\t%s", o, l, v, it}')
  # structure columns already measured (PASS1, complete rows) are reused
  b=$(awk -F'\t' -v id=$id 'NR>1 && $1==id && NF>=12 && $12!="" {print $6"\t"$7"\t"$8"\t"$9"\t"$10"\t"$11"\t"$12}' ${PASS1:-/dev/null})
  [[ -n $b ]] || b=$(env WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MIX=0 ONE=levels PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=8 MAXHUB=1000000000 STOPAFTERS0=1 $BIN $p 2>&1 | awk '
    /\] hubs [0-9]/{h=$0; sub(/.*\(of /,"",h); sub(/ cand.*/,"",h); c=$0; sub(/.*components /,"",c); split(c,cc,", largest "); comp=cc[1]; lg=cc[2]}
    /\] windows: /{w=$0; sub(/.*windows: /,"",w); sub(/ .*/,"",w)}
    /\] global columns: hub units/{g=$0; sub(/.*rigid /,"",g); r=g; sub(/,.*/,"",r); i=g; sub(/.*condensed /,"",i); sub(/ .*/,"",i)}
    /^S0FILLOBS/{f=$2}
    END{printf "%s\t%s\t%s\t%s\t%s\t%s\t%s", comp, lg, h, w, i, r, f}')
  echo "$id\t$a\t$b" >> $OUT
done
echo DONE >> $OUT
