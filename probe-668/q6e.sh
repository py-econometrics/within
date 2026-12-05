#!/bin/zsh
# #668 Q6e: hubs in reach order, kept while the coarse factor's fill stays within HUBFILL values per
# observation. Harness-level search: prefixes of 16, 32, 64, … hub levels, each built to the factor
# and stopped (STOPAFTERS0), until the fill passes the budget or all hubs are in; then one full run
# with the largest prefix that fits (no hubs if 16 already passes). Q3 settings otherwise.
cd /private/tmp/claude-501/s/336506033833/scratchpad
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=q3panels; HD=/private/tmp/claude-501/s/308351830966/scratchpad/hard
BIN=main-spike/prototypes/patch-coarse/target/release/generic; OUT=q6e.log
B=${HUBFILL:-0.30}
: > $OUT
common=(WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0 TAU=1e-2)
probe() { # panel k -> "fill units"
  env $common MAXHUB=$2 STOPAFTERS0=1 $BIN $1 2>&1 | awk '/hub units/{u=$0; sub(/.*hub units /,"",u); sub(/,.*/,"",u)} /^S0FILLOBS/{f=$2} END{print f, u}'
}
choose() { # panel -> chosen MAXHUB, and the trail
  local p=$1 k=16 best=0 prev=-1 f u trail=""
  while true; do
    read f u <<< "$(probe $p $k)"
    trail+="$k:$f "
    if (( f > B )); then break; fi
    best=$k
    if [[ $u == $prev ]]; then best=1000000; break; fi
    prev=$u; k=$(( k * 2 ))
  done
  echo "$best|$trail"
}
run() { # panel tag
  local p=$1 tag=$2 t0=$SECONDS r
  r=$(choose $p)
  echo "##### $tag hubfill$B  chosen MAXHUB ${r%%|*}  search ${r#*|} ($(( SECONDS - t0 )) s)" >> $OUT
  env $common MAXHUB=${r%%|*} /usr/bin/time -l $BIN $p 2>&1 \
    | grep -E 'global columns|S0FILLOBS|^RESULT|maximum resident|panicked' >> $OUT
}
panel() { local p=$PD/$1_$2; [ -d $p ] || p=$QD/$1_$2; echo $p; }
for n in 1000000 4000000; do for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do run $(panel $c $n) ${c}_$n; done; done
for p in $HD/*(/); do run $p hard_${p:t}; done
for n in 16000000 32000000; do for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
  [[ $n == 32000000 && $c == s1e4_* ]] && continue
  run $(panel $c $n) ${c}_$n
done; done
echo DONE >> $OUT
