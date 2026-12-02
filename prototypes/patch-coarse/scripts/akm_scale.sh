#!/bin/bash
# generic Schwarz+patch on AKM panels, one process at a time
cd "$(dirname "$0")"
for p in akm1m_ns akm1m_et akm3m_ns akm3m_et akm10m_ns akm10m_et akm30m_ns akm30m_et; do
  echo "##### $p"
  FILLSPLIT=1 ONE=schwarz COARSE=patch /usr/bin/time -l spike/target/release/generic gpanels/$p 2>&1 | grep -E "^\s+\[|^\s+N |FILLSPLIT|^BUILD|^RESULT|maximum resident|panicked"
done
