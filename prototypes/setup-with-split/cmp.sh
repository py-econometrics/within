#!/bin/bash
S="$1"; export RAYON_NUM_THREADS=4 PYTHONWARNINGS=ignore; OUT=$S/out/${V2:-proto}.jsonl; : > $OUT
for f in "$S"/cases/S_*.npz "$S"/cases/L_*.npz; do
  case "$(basename "$f")" in S_*) cfgs="default additive default_tol12";; *) cfgs="default additive";; esac
  for cfg in $cfgs; do for v in base ${V2:-proto}; do mkdir -p $S/out/$v
    l=$("$S/venv-$v/bin/python" -I "$S/harness/run_case.py" "$f" "$cfg" "$S/out/$v" 2>/dev/null) || l="{\"case\": \"$(basename $f .npz)\", \"cfg\": \"$cfg\", \"error\": true}"
    echo "{\"version\": \"$v\", ${l#\{}" >> $OUT; done; done; done
