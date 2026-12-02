#!/bin/bash
cd "$(dirname "$0")"
G=spike/target/release/generic
for d in akm1m_ns akm1m_et sparse3 chain3 barbell3 clustered3 imbal3 fixest3 akmreal akmlow akmdisc hubk randk disck expander2 grid2 chain2; do
  cfgs="ONE=schwarz,COARSE=patch"
  case $d in randk|disck|expander2|grid2|chain2) cfgs="ONE=schwarz,COARSE=none $cfgs";; esac
  for cfg in $cfgs; do
    echo "##### $d | $cfg"
    env ${cfg//,/ } timeout 400 /usr/bin/time -l $G gpanels/$d 2>&1 | grep -E "top-|components \(|hubs |windows:|local spectral|global columns|Z, SZ|LDLᵀ|^BUILD|^RESULT|maximum resident|panicked" || echo "  (timeout or crash)"
  done
done
