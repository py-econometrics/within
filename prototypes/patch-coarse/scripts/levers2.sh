#!/bin/bash
cd "$(dirname "$0")"
run() { echo "##### $1 | $2"; env $2 /usr/bin/time -l spike/target/release/patch-spike panels/$1 2>&1 | grep -E "within Schwarz|θmax|S₀ =|^BUILD|^RESULT|maximum resident"; }
for p in 10m_ns 10m_et; do run $p "DENSESZ=1 MODE=additive"; run $p "DENSESZ=1 ONE=levels"; done
