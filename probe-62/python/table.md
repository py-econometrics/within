# within-py one-shot `solve`, 10M difficult panel, Ctrl-C (SIGINT) and `timeout=`

Latency from the signal or the deadline to the exception in Python; 20 per cell at uniform random instants, a raise after the solve ended counts as completed.

| threads | mode | stopped | raised | median | max | completed |
|---|---|---|---|---|---|---|
| 1 | sigint | 19 | KeyboardInterrupt | 43.2 ms | 85.1 ms | 1 |
| 1 | timeout | 20 | TimeoutError | 8.7 ms | 34.2 ms | 0 |
| 4 | sigint | 14 | KeyboardInterrupt | 31.1 ms | 61.9 ms | 6 |
| 4 | timeout | 10 | TimeoutError | 3.5 ms | 14.4 ms | 10 |
