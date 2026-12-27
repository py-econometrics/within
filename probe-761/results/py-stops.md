| rows | columns | threads | stop by | whole call s | stops | median ms | worst ms | load |
|---|---|---|---|---|---|---|---|---|
| 10000000 | 8 | 1 | timeout | 6.37 | 20 | 0.5 | 13.7 | 13 |
| 10000000 | 8 | 1 | Ctrl-C | 6.37 | 20 | 32.2 | 57.0 | 16 |
solves again, same bits: True
| 10000000 | 8 | 4 | timeout | 1.98 | 20 | 0.5 | 31.6 | 15 |
| 10000000 | 8 | 4 | Ctrl-C | 1.98 | 20 | 16.6 | 53.6 | 14 |
solves again, same bits: True
| 10000000 | 1 | 1 | timeout | 1.56 | 19 | 0.5 | 15.1 | 13 |
| 10000000 | 1 | 1 | Ctrl-C | 1.56 | 20 | 39.7 | 69.2 | 12 |
solves again, same bits: True
| 10000000 | 1 | 4 | timeout | 0.66 | 17 | 0.6 | 19.9 | 12 |
| 10000000 | 1 | 4 | Ctrl-C | 0.66 | 17 | 26.9 | 53.4 | 11 |
solves again, same bits: True
