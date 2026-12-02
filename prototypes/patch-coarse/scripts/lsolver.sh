#!/bin/bash
# Schwarz alone vs Schwarz+patch as within's local solver gets more exact
cd "$(dirname "$0")"
for d in akm1m_ns akm1m_et akmreal expander2 imbal3 fixest3 sparse3; do
  for ls in "SCHUR=approx" "SCHUR=exact SPLIT=8" "SCHUR=exact SPLIT=32"; do
    for c in none patch; do
      r=$(env $ls ONE=schwarz COARSE=$c timeout 400 spike/target/release/generic gpanels/$d 2>&1 | grep -E "^RESULT" | sed -E 's/.*1e-5\/6\/7\/8: ([0-9 \/]+).*build ([0-9.]+s).*/\1 build \2/')
      echo "$d | $ls | $c | ${r:-timeout or crash}"
    done
  done
done
