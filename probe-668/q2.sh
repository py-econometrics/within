#!/bin/zsh
# #668 Q2: heap by build phase (counting allocator), within's LSMR, 1M. Heap bytes are deterministic
# up to scheduling, so one run per arm; RSS for comparison.
PD=/private/tmp/claude-501/-Users-kristof-Projects-within/3a4848bb-aaa6-4267-a320-6de0f73ac58e/scratchpad/spike
BIN=/private/tmp/claude-501/s/336506033833/scratchpad/main-spike/prototypes/patch-coarse/target/release/generic
OUT=/private/tmp/claude-501/s/336506033833/scratchpad/q2.log
: > $OUT
# cell:arm:COARSE:CONDTAU:TAU
RUNS=(
  m001_ns:schwarz:none:-1:0.1 m001_ns:cand:patch:-1:0.1 m001_ns:isl0.1:patch:0.1:0.1
  m05_ns:schwarz:none:-1:0.1 m05_ns:cand:patch:-1:0.1 m05_ns:isl0.1:patch:0.1:0.1 m05_ns:win1e-2:patch:-1:1e-2
  m05_et:schwarz:none:-1:0.1 m05_et:cand:patch:-1:0.1
  s1e4_ns:schwarz:none:-1:0.1 s1e4_ns:cand:patch:-1:0.1
  s1e4_et:schwarz:none:-1:0.1 s1e4_et:cand:patch:-1:0.1
)
for r in $RUNS; do
  p=(${(s/:/)r})
  echo "##### ${p[1]} ${p[2]}" >> $OUT
  WLSMR=1 COARSE=${p[3]} CONDTAU=${p[4]} TAU=${p[5]} LOCALMIX=1 LIVEREL=1e-12 MAXIT=20000 FILLSPLIT=1 \
    ONE=schwarz MIX=0 /usr/bin/time -l $BIN $PD/${p[1]}_1000000 2>&1 \
    | grep -E "^HEAP|^RESULT|maximum resident|panicked|error" >> $OUT
done
echo DONE >> $OUT
