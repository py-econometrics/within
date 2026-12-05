cd /Users/kristof/Projects/within
FROZEN="BENCH=1 SOLVER=lsmr MAXIT=1500 CONDENSE=1 PIVCHOL=0 THETA=0.5 TAUS=1e-2 STRUCT=0 CGAUGE=1 BLOCK=1 CUT=1e-11 BUFCAP=32 ZNULL=1e-13"
for n in 3000000 10000000; do for s in ns et; do for h in 0 1; do
  echo "##### $n 0.05 $s HARM=$h"
  /usr/bin/time -l env $FROZEN HARM=$h /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/dvenv/bin/python /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/sparse7.py $n 0.05 $s 2>&1 | grep -E '^=== |coarse solve|LSMR|Error|Traceback|maximum resident|real'
done; done; done
