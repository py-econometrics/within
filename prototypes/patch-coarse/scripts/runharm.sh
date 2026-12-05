cd /Users/kristof/Projects/within
for a in "50000 0.05 ns" "250000 0.05 ns" "50000 0.05 et" "250000 0.05 et"; do
  for h in "HARM=0" "HARM=1 BUFCAP=32" "HARM=1 BUFCAP=64" "HARM=2 BUFCAP=128"; do
    echo "##### $a $h"
    env CONDENSE=1 PIVCHOL=0 THETA=0.5 TAUS=1e-2 STRUCT=0 CGAUGE=1 BLOCK=1 CUT=1e-11 $h /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/dvenv/bin/python /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/sparse7.py $a 2>&1 | grep -E 'coarse solve|PCG|Error|error'
  done
done
