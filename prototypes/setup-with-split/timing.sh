#!/bin/bash
S="$1"; OUT=$S/out/proto_timing3.jsonl; : > $OUT
specs=("L_random_5fe diag" "L_random_5fe default" "L_random_5fe additive" "L_imbalanced_4fe default" "L_fixest_simple_2fe default" "L_fixest_simple_3fe default" "L_fixest_difficult_3fe_weighted default" "L_akm_realistic_3fe default" "L_slopes_simple_firm1 default" "L_slopes_simple_firm1 additive" "L_slopes_akm_worker2 default")
for th in 1 4; do for spec in "${specs[@]}"; do set -- $spec
  for rep in 1 2 3 4 5 6 7; do for v in base proto2 proto3; do
    l=$(RAYON_NUM_THREADS=$th "$S/venv-$v/bin/python" -I "$S/harness/timeit.py" "$S/cases/$1.npz" "$2")
    echo "{\"version\": \"$v\", \"threads\": $th, ${l#\{}" >> $OUT; done; done; done; done
