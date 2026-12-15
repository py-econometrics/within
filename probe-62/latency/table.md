# Stop latency, decided points only (within#563)

Raise at a uniform random instant over design + setup + solve; latency from the raise to the call's return. 40 stops per config, release, M2 Max, load 9–18.

| panel | threads | precond | phase | stops | latency median | p90 | max | first point seen at the max |
|---|---|---|---|---|---|---|---|---|
| difficult:10000000 | 1 | default | setup | 1 | 91.4 ms | 91.4 ms | 91.4 ms | reduce.energies.end |
| difficult:10000000 | 1 | default | solve | 36 | 22.8 ms | 63.3 ms | 80.2 ms | ac.packed.end |
| difficult:10000000 | 1 | schwarz | setup | 20 | 2.2 ms | 83.0 ms | 87.1 ms | ac.packed.end |
| difficult:10000000 | 1 | schwarz | solve | 16 | 26.6 ms | 37.8 ms | 50.5 ms | fit |
| difficult:10000000 | 4 | default | design | 1 | 1.8 ms | 1.8 ms | 1.8 ms | design.incidence |
| difficult:10000000 | 4 | default | setup | 1 | 15.7 ms | 15.7 ms | 15.7 ms | reduce.energies.end |
| difficult:10000000 | 4 | default | solve | 37 | 10.9 ms | 29.5 ms | 45.2 ms | ac.pivot |
| difficult:10000000 | 4 | schwarz | design | 1 | 2.8 ms | 2.8 ms | 2.8 ms | design.incidence |
| difficult:10000000 | 4 | schwarz | setup | 30 | 6.9 ms | 29.5 ms | 40.0 ms | reduce.energies.end |
| difficult:10000000 | 4 | schwarz | solve | 9 | 12.4 ms | 17.6 ms | 17.6 ms | solve.rhs |
| random:10000000 | 4 | default | design | 1 | 2.4 ms | 2.4 ms | 2.4 ms | design.term |
| random:10000000 | 4 | default | setup | 9 | 8.9 ms | 33.1 ms | 33.1 ms | reduce.energies.end |
| random:10000000 | 4 | default | solve | 28 | 11.2 ms | 26.6 ms | 30.1 ms | lsmr.iter |
| slopes:1000000 | 4 | default | design | 1 | 0.2 ms | 0.2 ms | 0.2 ms | design.term |
| slopes:1000000 | 4 | default | setup | 17 | 3.4 ms | 11.4 ms | 13.0 ms | reduce.slopes |
| slopes:1000000 | 4 | default | solve | 16 | 2.2 ms | 8.0 ms | 9.5 ms | fit |

('difficult:10000000', 1, 'default'): 3 raises landed after the call returned

('difficult:10000000', 1, 'schwarz'): 4 raises landed after the call returned

('difficult:10000000', 4, 'default'): 1 raises landed after the call returned

('random:10000000', 4, 'default'): 2 raises landed after the call returned

('slopes:1000000', 4, 'default'): 6 raises landed after the call returned

# Stop latency, decided points + inner points

| panel | threads | precond | phase | stops | latency median | p90 | max | first point seen at the max |
|---|---|---|---|---|---|---|---|---|
| difficult:10000000 | 1 | default | setup | 2 | 0.9 ms | 1.4 ms | 1.4 ms | energies.level |
| difficult:10000000 | 1 | default | solve | 37 | 8.7 ms | 24.9 ms | 41.2 ms | ac.packed |
| difficult:10000000 | 1 | schwarz | setup | 24 | 1.4 ms | 15.9 ms | 20.2 ms | ac.packed |
| difficult:10000000 | 1 | schwarz | solve | 16 | 13.1 ms | 33.8 ms | 35.2 ms | lsmr.iter |
| difficult:10000000 | 4 | default | design | 1 | 1.2 ms | 1.2 ms | 1.2 ms | design.incidence |
| difficult:10000000 | 4 | default | solve | 37 | 3.4 ms | 14.2 ms | 21.0 ms | ac.pivot |
| difficult:10000000 | 4 | schwarz | design | 1 | 2.0 ms | 2.0 ms | 2.0 ms | design.incidence |
| difficult:10000000 | 4 | schwarz | setup | 24 | 2.1 ms | 10.2 ms | 15.6 ms | ac.exact.rows |
| difficult:10000000 | 4 | schwarz | solve | 15 | 6.0 ms | 18.3 ms | 19.8 ms | lsmr.staged |
| random:10000000 | 4 | default | design | 1 | 5.7 ms | 5.7 ms | 5.7 ms | design.incidence |
| random:10000000 | 4 | default | setup | 5 | 2.6 ms | 30.4 ms | 30.4 ms | energies.level |
| random:10000000 | 4 | default | solve | 26 | 7.8 ms | 13.2 ms | 19.7 ms | lsmr.iter |
| slopes:1000000 | 4 | default | design | 1 | 0.2 ms | 0.2 ms | 0.2 ms | design.term |
| slopes:1000000 | 4 | default | setup | 19 | 4.2 ms | 11.9 ms | 13.0 ms | reduce.slopes |
| slopes:1000000 | 4 | default | solve | 19 | 1.2 ms | 3.5 ms | 4.0 ms | lsmr.iter |

('difficult:10000000', 1, 'default'): 1 raises landed after the call returned

('difficult:10000000', 4, 'default'): 2 raises landed after the call returned

('random:10000000', 4, 'default'): 8 raises landed after the call returned

('slopes:1000000', 4, 'default'): 1 raises landed after the call returned
