#!/bin/bash
# θ spectrum of Schwarz alone / Schwarz+patch (mix, no mix), default and exact local solver
cd "$(dirname "$0")"
for d in akm1m_ns akm1m_et akmreal expander2 imbal3 fixest3 sparse3; do
  for ls in "SCHUR=approx" "SCHUR=exact SPLIT=8"; do
    for c in "COARSE=none" "COARSE=patch MIX=1" "COARSE=patch MIX=0"; do
      out=$(env $ls $c KAPPA=80 ONE=schwarz timeout 400 spike/target/release/generic gpanels/$d 2>&1)
      k=$(echo "$out" | grep -E "^KAPPA" | sed -E 's/^KAPPA [^:]*: //')
      it=$(echo "$out" | grep -E "^RESULT" | sed -E 's/.*1e-5\/6\/7\/8: ([0-9 \/]+).*/\1/; s/.* \/ //')
      cols=$(echo "$out" | grep -oE "coarse [0-9]+" | head -1 | cut -d" " -f2)
      echo "$d | $ls | $c | its ${it} | cols $cols | $k"
    done
  done
done
