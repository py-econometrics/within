cd /Users/kristof/Projects/within
for cfg in "S0CUT=1e-12" "S0CUT=1e-16" "CGAUGE=1 S0CUT=1e-12" "CGAUGE=1 S0CUT=1e-16"; do
  echo "##### $cfg"
  env CONDENSE=1 PIVCHOL=0 THETA=0.5 TAUS=1e-2 STRUCT=0 $cfg /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/dvenv/bin/python /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/sparse7.py 250000 0.05 ns 2>&1 | grep -vE '^=== |θmax|strength'
done
