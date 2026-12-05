cd /Users/kristof/Projects/within
FROZEN="ONE=as TAUS=0.1 PARTS=48 POU=mult SOLVER=lsmr MAXIT=1500 BLOCK=1 CUT=1e-11 PIVCHOL=0 STRUCT=0 THETA=0.5"
run() { echo "##### $1 | $2"; env $FROZEN $1 /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/dvenv/bin/python /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/geneo.py $2 2>&1 | grep -E '^=== |GenEO|coarse solve|LSMR|Error|Traceback' ; }
run "" "250000 0.05 ns"
run "" "250000 0.05 et"
run "" "50000 0.05 et"
run "" "1000000 0.05 ns"
for m in 0.001 0.05; do for s in ns et; do run "BENCH=1" "1000000 $m $s"; done; done
for e in 1e-2 1e-4; do run "EPS=$e" "250000 0.05 ns"; done
for sd in 8 9; do for s in ns et; do run "SEED=$sd" "250000 0.05 $s"; done; done
for s in ns et; do run "BENCH=1" "1000000 1.0 $s"; done
