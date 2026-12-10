# Reduced-system setup through `with_split`

Prototype for the setup regression #582 introduced (Schwarz setup on random 5-FE 25.8 → 60.3 ms at 1 thread).

- Step 1: `column_energies` and `partial_out` run through `with_split` instead of `design.dynamic()`.
- Step 2: `column_energies` gathers `own` in the first live column's pass and settles each column in the
  last live column's clearing pass: two passes over a level's rows instead of four where `e` has one live column.

Results are bit-identical to main (03524c8c) on 123 case/config pairs (`cmp.sh`); timing is
`timing.sh` (7 interleaved processes, best of 3 solves each, median reported), raw rows in `timing.jsonl`.
Cases come from `gen.py` (benchmarks/_problems.py generators).
