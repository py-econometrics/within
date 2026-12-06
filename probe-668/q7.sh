#!/bin/zsh
# #668 Q7: can the construction be simpler? All arms under Q6's rule (hubs in reach order while the
# coarse factor's fill stays within 0.30 values/obs; doubling search as in q6e.sh).
#  1. PENCILM=levels: the windows' M_w is the level blocks' pseudo-inverses (from S's own diagonal
#     blocks), not within's Schwarz cut to the window. τ swept, since θ is now against another map.
#  3. HUBF: the hub threshold (reach > HUBF × mean) lowered to 4, 2 and 0 (every level a candidate),
#     leaving the fill cap alone to pick the hubs.
#  2. θmax: logged on every run here; a fixed-θmax arm follows once the spread is known.
cd /private/tmp/claude-501/s/336506033833/scratchpad
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=q3panels
BIN=main-spike/prototypes/patch-coarse/target/release/generic; OUT=${OUT:-q7.log}
B=0.30
: > $OUT
common=(WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0 TAU=1e-2)
probe() { # panel k envs... -> "fill units"
  local p=$1 k=$2; shift 2
  env $common "$@" MAXHUB=$k STOPAFTERS0=1 $BIN $p 2>&1 | awk '/hub units/{u=$0; sub(/.*hub units /,"",u); sub(/,.*/,"",u)} /^S0FILLOBS/{f=$2} END{print f, u}'
}
choose() { # panel envs... -> "maxhub|trail"
  local p=$1; shift
  local k=16 best=0 prev=-1 f u trail=""
  while true; do
    read f u <<< "$(probe $p $k "$@")"
    trail+="$k:$f "
    if (( f > B )); then break; fi
    best=$k
    if [[ $u == $prev ]]; then best=1000000000; break; fi
    prev=$u; k=$(( k * 2 ))
  done
  echo "$best|$trail"
}
run() { # panel tag envs...
  local p=$1 tag=$2; shift 2
  local t0=$SECONDS r
  r=$(choose $p "$@")
  echo "##### $tag  chosen MAXHUB ${r%%|*}  search ${r#*|} ($(( SECONDS - t0 )) s)" >> $OUT
  env $common "$@" MAXHUB=${r%%|*} /usr/bin/time -l $BIN $p 2>&1 \
    | grep -E 'θmax\(M1 S\)|local spectral test|global columns|S0FILLOBS|^BUILD|^RESULT|maximum resident|panicked' >> $OUT
}
panel() { local p=$PD/$1_$2; [ -d $p ] || p=$QD/$1_$2; echo $p; }
for n in 1000000 4000000; do
  for c in m05_ns m05_et; do
    for t in 3e-3 1e-2 3e-2 1e-1; do run $(panel $c $n) "${c}_$n levels_tau$t" PENCILM=levels TAU=$t; done
  done
  for c in m001_ns m001_et s1e4_ns s1e4_et; do
    for t in 1e-2 3e-2; do run $(panel $c $n) "${c}_$n levels_tau$t" PENCILM=levels TAU=$t; done
  done
  for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
    for h in 4 2 0; do run $(panel $c $n) "${c}_$n hubf$h" HUBF=$h; done
  done
done
echo DONE >> $OUT
