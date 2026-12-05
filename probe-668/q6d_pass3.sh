#!/bin/zsh
# #668 Q6d pass 3: hub prefixes of 128 and 256 levels in reach order, to place the cut between the fill and the iterations.
# 4/16/32M), with the first ~16 hub levels carrying ~85% of it. So a border-degree cap cannot bind
# harder at 32M than at 4M. Here: where does m05's 32M fill come from (FILLSPLIT + BORDERLAST), and what
# do a constant hub count (16, 64) and no hubs cost, against Q3 (cap ⌈√n/4⌉)?
cd /private/tmp/claude-501/s/336506033833/scratchpad
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
QD=q3panels; BIN=main-spike/prototypes/patch-coarse/target/release/generic; OUT=q6d/pass3.log
: > $OUT
run() { local p=$1 tag=$2; shift 2; echo "##### $tag" >> $OUT
  env WLSMR=1 COARSE=patch CONDTAU=-1 LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 ONE=schwarz MIX=0 TAU=1e-2 "$@" \
    /usr/bin/time -l $BIN $p 2>&1 | grep -E 'FILLSPLIT|global columns|LDLᵀ of S₀:|^RESULT|maximum resident|panicked' | grep -v HEAP >> $OUT; }
panel() { local p=$PD/$1_$2; [ -d $p ] || p=$QD/$1_$2; echo $p; }

for n in 16000000 32000000; do for c in m05_ns m05_et m001_ns m001_et; do
  for h in 128 256; do
    if [[ $h == 0 ]]; then run $(panel $c $n) "${c}_$n nohub" DROP=hub MAXHUB=1000000
    else run $(panel $c $n) "${c}_$n maxhub$h" MAXHUB=$h; fi
  done
done; done
echo DONE >> $OUT
