| panel/precond | threads | phase | stops | median | p90 | max |
|---|---|---|---|---|---|---|
| difficult:10000000/default | 1 | setup | 3 | 0.9 ms | 1.1 ms | 1.1 ms |
| difficult:10000000/default | 1 | solve | 36 | 21.0 ms | 44.9 ms | 69.6 ms |
| difficult:10000000/default | 4 | design | 2 | 4.6 ms | 5.2 ms | 5.2 ms |
| difficult:10000000/default | 4 | solve | 38 | 4.8 ms | 21.4 ms | 25.8 ms |
| difficult:10000000/schwarz | 1 | setup | 19 | 0.4 ms | 20.2 ms | 29.0 ms |
| difficult:10000000/schwarz | 1 | solve | 21 | 20.8 ms | 39.8 ms | 41.7 ms |
| difficult:10000000/schwarz | 4 | setup | 21 | 3.5 ms | 15.3 ms | 17.8 ms |
| difficult:10000000/schwarz | 4 | solve | 18 | 5.6 ms | 19.8 ms | 19.9 ms |
| random:10000000/default | 4 | setup | 8 | 0.7 ms | 1.6 ms | 1.6 ms |
| random:10000000/default | 4 | solve | 29 | 6.4 ms | 19.2 ms | 28.2 ms |
| slopes:1000000/default | 4 | design | 1 | 0.4 ms | 0.4 ms | 0.4 ms |
| slopes:1000000/default | 4 | setup | 13 | 4.8 ms | 7.4 ms | 7.9 ms |
| slopes:1000000/default | 4 | solve | 18 | 1.2 ms | 2.7 ms | 2.9 ms |

difficult:10000000/default, 1 threads: 1 raises landed after the call returned

difficult:10000000/schwarz, 4 threads: 1 raises landed after the call returned

random:10000000/default, 4 threads: 3 raises landed after the call returned

slopes:1000000/default, 4 threads: 8 raises landed after the call returned
