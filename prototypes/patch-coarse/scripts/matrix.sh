#!/bin/bash
cd "$(dirname "$0")"
G=spike/target/release/generic
for d in akm1m_ns akm1m_et sparse3 chain3 barbell3 clustered3 imbal3 fixest3 akmreal akmlow akmdisc hubk randk disck expander2 grid2 chain2; do
  for cfg in "ONE=schwarz" "ONE=coarse" "ONE=levels COARSE=none" "ONE=levels"; do
    echo "##### $d | $cfg"
    env $cfg timeout 400 /usr/bin/time -l $G gpanels/$d 2>&1 | grep -E "eliminated term|hubs |global columns|Z, SZ|LDLᵀ|^BUILD|^RESULT|maximum resident|panicked|rung" || echo "  (timeout or crash)"
  done
done
