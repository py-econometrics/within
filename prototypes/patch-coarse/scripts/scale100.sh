#!/bin/bash
# seed check at 30M, then 100M; one process at a time
cd "$(dirname "$0")"
run() { echo "##### $1 $2"; /usr/bin/time -l spike/target/release/patch-spike panels/$1 2>&1 | grep -E "^\s*\[|^BUILD|^RESULT|^\s+N |real|maximum resident"; }
for s in et ns; do
  PSEED=43 ./dvenv/bin/python dump.py 30000000 0.05 $s panels/30m_${s}_s43 && run 30m_${s}_s43 "seed 43"
done
for s in ns et; do
  echo "free pages before 100M $s dump: $(vm_stat | awk '/Pages free/ {print $3}')"
  /usr/bin/time -l ./dvenv/bin/python dump.py 100000000 0.05 $s panels/100m_$s 2>&1 | grep -E "dumped|real|maximum resident" || exit 1
  run 100m_$s "seed 42"
  rm -rf panels/100m_$s
done
