cd /Users/kristof/Projects/within
FROZEN="MAXIT=1500 CONDENSE=1 PIVCHOL=0 THETA=0.5 TAUS=1e-2 STRUCT=0 CGAUGE=1 BLOCK=1 CUT=1e-11 HARM=1 BUFCAP=32 ZNULL=1e-13"
run() { echo "##### $1 | $2"; env $FROZEN $1 /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/dvenv/bin/python /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/sparse7.py $2 2>&1 | grep -E '^=== |coarse solve|PCG|LSMR|Error|Traceback' ; }
# A: 1M near-shared floor, LSMR vs PCG (harness seed 7)
run "SOLVER=lsmr,pcg" "1000000 0.05 ns"
# B: #619 panels (seed 42), 1M
for m in 0.001 0.05 1.0; do for s in ns et; do run "SOLVER=lsmr BENCH=1" "1000000 $m $s"; done; done
# C: other epsilon, 250k
for e in 1e-2 1e-4; do run "SOLVER=lsmr EPS=$e" "250000 0.05 ns"; done
# D: other seeds, 250k
for sd in 8 9; do for s in ns et; do run "SOLVER=lsmr SEED=$sd" "250000 0.05 $s"; done; done
# baselines for mobility 1.0 on main's Schwarz (within LSMR, tol 1e-8)
for s in near_shared_year experience_tenure; do echo "##### baseline schwarz 1.0 $s"; /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/dvenv/bin/python /private/tmp/claude-501/-Users-kristof-Projects-within/76485abc-09c3-499d-9369-9b2fe0b6a519/scratchpad/coarse_bench.py 1.0 $s 1000000 schwarz 2>&1 | tail -1; done
