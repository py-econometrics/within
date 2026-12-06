#!/bin/zsh
# #668 Q8: hubs and windows under one fill budget of 0.30 values/obs. Windows tested against the level
# blocks, unweighted (PENCILM=levels, τ 0.1) or at within's partition weights (PENCILM=dlevels: τ·(c+1)
# per dof, through D L⁺ D; τ 1e-2 and 3e-2), candidates below TAU·θmax, kept in score order while the factor fits
# (FILLBUDGET's symbolic search, hubs and islands forced). The hub prefix (reach order) is chosen
# outside by doubling, with one of two priorities:
#   hubsfirst: the largest prefix whose hubs and islands alone fit; windows get what is left.
#   winfirst:  the largest prefix that still leaves every window candidate in; hubs get what is left.
# Waits for q7 (4-thread cap).
while pgrep -f q7.sh >/dev/null; do sleep 30; done
cd /private/tmp/claude-501/s/336506033833/scratchpad
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=q3panels
BIN=main-spike/prototypes/patch-coarse/target/release/generic; OUT=${OUT:-q8.log}
B=0.30
: > $OUT
common=(WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0
        FILLBUDGET=$B HUBRULE=forced)
probe() { # panel k envs... -> "fill units winkept wintotal"
  local p=$1 k=$2; shift 2
  env $common "$@" MAXHUB=$k STOPAFTERS0=1 $BIN $p 2>&1 | awk '
    /hub units/{u=$0; sub(/.*hub units /,"",u); sub(/,.*/,"",u)}
    /FILLBUDGET target/{w=$0; sub(/.*windows \(/,"",w); sub(/\).*/,"",w); split(w,a,", ")}
    /^S0FILLOBS/{f=$2}
    END{print f, u, a[1], a[2]}'
}
choose() { # mode panel envs... -> "maxhub|trail"
  local mode=$1 p=$2; shift 2
  local k=0 best=-1 prev=-1 f u wk wt trail=""
  while true; do
    read f u wk wt <<< "$(probe $p $k "$@")"
    trail+="$k:$f:$wk/$wt "
    if (( f > B + 1e-9 )); then break; fi
    if [[ $mode == winfirst && $wk != $wt ]]; then break; fi
    best=$k
    if [[ $u == $prev ]]; then best=1000000000; break; fi
    prev=$u
    if (( k == 0 )); then k=16; else k=$(( k * 2 )); fi
  done
  (( best < 0 )) && best=0
  echo "$best|$trail"
}
run() { # mode panel tag envs...
  local mode=$1 p=$2 tag=$3; shift 3
  local t0=$SECONDS r
  r=$(choose $mode $p "$@")
  echo "##### $tag $mode  chosen MAXHUB ${r%%|*}  search ${r#*|} ($(( SECONDS - t0 )) s)" >> $OUT
  env $common "$@" MAXHUB=${r%%|*} /usr/bin/time -l $BIN $p 2>&1 \
    | grep -E 'θmax\(M1 S\)|local spectral test|FILLBUDGET target|global columns|S0FILLOBS|^BUILD|^RESULT|maximum resident|panicked' >> $OUT
}
panel() { local p=$PD/$1_$2; [ -d $p ] || p=$QD/$1_$2; echo $p; }
for n in 1000000 4000000; do
  for c in m05_ns m05_et m001_ns m001_et s1e4_ns s1e4_et; do
    for arm in schwarz:1e-2 levels:0.1 dlevels:1e-2 dlevels:3e-2; do
      for mode in hubsfirst winfirst; do
        run $mode $(panel $c $n) "${c}_$n ${arm%%:*}_tau${arm##*:}" PENCILM=${arm%%:*} TAU=${arm##*:}
      done
    done
  done
done
echo DONE >> $OUT
