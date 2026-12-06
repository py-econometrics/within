#!/bin/zsh
# #668 Q10: the simplified construction to scale, with fast probes. Windows tested against D L⁺ D
# (PENCILM=dlevels, τ 3e-2), θmax fixed at 2 (no Lanczos steps), hubs over 4× mean reach, windows
# first under one fill budget of 0.30 values/obs. The hub-prefix probes run on the level-block map (ONE=levels): with θmax fixed and the weights from the spike's own counts, they build the same columns without within's Schwarz (checked: identical fill and windows on 4 probes).
# (FILLBUDGET search and doubling over the hub prefix as in q8.sh.)

cd /private/tmp/claude-501/s/336506033833/scratchpad
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=q3panels
BIN=main-spike/prototypes/patch-coarse/target/release/generic; OUT=${OUT:-q10.log}
B=0.30
: > $OUT
common=(WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0
        FILLBUDGET=$B HUBRULE=forced)
probe() { # panel k envs... -> "fill units winkept wintotal"
  local p=$1 k=$2; shift 2
  env $common "$@" MAXHUB=$k STOPAFTERS0=1 ONE=levels $BIN $p 2>&1 | awk '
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
best=(PENCILM=dlevels TAU=3e-2 TMAXFIX=2 HUBF=4)
for n in 1000000 4000000 16000000; do
  for c in m05_ns m05_et m001_ns m001_et s1e4_ns s1e4_et; do run winfirst $(panel $c $n) "${c}_$n best" $best; done
done
for c in m05_ns m05_et m001_ns m001_et; do run winfirst $(panel $c 32000000) "${c}_32000000 best" $best; done
echo DONE >> $OUT
