#!/bin/zsh
# Screen: the patch spike on main's Schwarz (level subdomains, #665), 1M, six unweighted cells.
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/screen.log
: > $OUT
for c in m001_ns m001_et m05_ns m05_et s1e4_ns s1e4_et; do
  P=$PD/${c}_1000000
  for arm in patch:1 patch:2 patch:3 none:1; do
    echo "##### $c ${arm%%:*} rep ${arm##*:}" >> $OUT
    LIVEREL=1e-12 MAXIT=30000 FILLSPLIT=1 ONE=schwarz MIX=0 COARSE=${arm%%:*} /usr/bin/time -l $BIN $P 2>&1 \
      | grep -E "^\s+\[|^\s+N |LIVEREL|^BUILD|^RESULT|maximum resident|panicked|error" >> $OUT
  done
done
echo DONE >> $OUT
