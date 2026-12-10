# Reduced-system setup through `with_split`

Prototype for the setup regression #582 introduced (Schwarz setup on random 5-FE 25.8 → 60.3 ms at 1 thread).

- Step 1: `column_energies` and `partial_out` run through `with_split` instead of `design.dynamic()`.
- Step 2: `column_energies` gathers `own` in the first live column's pass and settles each column in the
  last live column's clearing pass: two passes over a level's rows instead of four where `e` has one live column.
- Step 3: dispatch these once-a-solve passes narrowly (`with_eliminated`: `e`'s shape and `W` only;
  `NoKept` for `partial_out`, `DynamicKept` for `column_energies`) instead of `with_split`'s full product.
  Release `lib_within` `__text` 7.35 MB (main) → 11.18 MB (steps 1–2) → 7.91 MB (step 3); touch-rebuild
  of `within-py` in release 126 s → 194 s → 137 s; speed equal to steps 1–2 within ~1 ms (`timing-narrow.jsonl`).

Results are bit-identical to main (03524c8c) on 123 case/config pairs (`cmp.sh`); timing is
`timing.sh` (7 interleaved processes, best of 3 solves each, median reported), raw rows in `timing.jsonl`.
Cases come from `gen.py` (benchmarks/_problems.py generators).
