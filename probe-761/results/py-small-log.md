Fastest `Solver.solve_batch` call in µs, best of 5 processes, one thread; the log goes to `/dev/null`.

| rows | columns | main | no log | Info | Debug |
|---|---|---|---|---|---|
| 1000 | 1 | 31.5 | 35.1 | 59.2 | 66.5 |
| 1000 | 8 | 227.0 | 238.8 | 265.6 | 372.1 |
| 10000 | 1 | 481.5 | 484.3 | 510.3 | 524.1 |
| 30000 | 1 | 578.7 | 571.5 | 596.7 | 611.6 |
