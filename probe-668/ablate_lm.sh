#!/bin/zsh
# Which column family buys what: the patch space on main's Schwarz at 1M, one family at a time.
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/ablate_lm.log
: > $OUT
typeset -A ARMS
ARMS=(
  all ""
  only_hub rigid,condensed,patch
  only_rigid hub,condensed,patch
  only_condensed hub,rigid,patch
  only_patch hub,rigid,condensed
  drop_hub hub
  drop_rigid rigid
  drop_condensed condensed
  drop_patch patch
)
for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
  P=$PD/${c}_1000000
  for a in all only_hub only_rigid only_condensed only_patch drop_hub drop_rigid drop_condensed drop_patch; do
    echo "##### $c $a" >> $OUT
    DROP=${ARMS[$a]} LOCALMIX=1 LIVEREL=1e-12 MAXIT=30000 FILLSPLIT=1 ONE=schwarz MIX=0 COARSE=patch \
      /usr/bin/time -l $BIN $P 2>&1 \
      | grep -E "global columns|local spectral test|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
  done
done
echo DONE >> $OUT
