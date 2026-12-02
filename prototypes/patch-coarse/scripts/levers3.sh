#!/bin/bash
cd "$(dirname "$0")"
for mob in 0.001 1.0; do for s in ns et; do [ -d panels/1m_${s}_m$mob ] || ./dvenv/bin/python dump.py 1000000 $mob $s panels/1m_${s}_m$mob >/dev/null; done; done
run() { echo "##### $1 | $2"; env $2 /usr/bin/time -l spike/target/release/patch-spike panels/$1 2>&1 | grep -E "^RESULT|maximum resident"; }
for p in 1m_ns_m0.001 1m_et_m0.001 1m_ns 1m_et 1m_ns_m1.0 1m_et_m1.0 3m_ns 3m_et 30m_ns_s43 30m_et_s43; do
  run $p "DENSESZ=1"; run $p "DENSESZ=1 ONE=levels"
done
