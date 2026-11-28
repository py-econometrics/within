# probe-614

Harness and results for #614 (raw slope basis with same-effect pairs in Schwarz).

- `bench614.sh`: interleaved rotated rounds, base (f93b6527) vs candidate, 5 rounds below 4M rows, 3 at 4M and above; `summary.txt` is `summ.py` over `sorted`, `promise` and `agg`.
- `q23.sh` / `q23.log`: one pass per origin and layout (iterations repeat bit for bit).
- First candidate (`sorted`, `promise`, `agg`): `PROBE_BASIS=raw PROBE_ORIGIN=mean PROBE_SAME_PAIRS=1`.
- Final candidate (`final`, `bench614d.sh`): `PROBE_BASIS=raw PROBE_ORIGIN=mean PROBE_SAME_PAIRS=diag PROBE_RAW_ELIM=0 PROBE_RAW_GROUPED=0`. `flat` compares it with the grouped build; `sorted2` / `promise2` measured the grouped build.
- `screening/`: the Python exact-solve PCG scripts that motivated #613. They do not reproduce within's solver (`rc.py`: their orthogonal layout exceeds 3000 iterations at 60k where within converges in 208 with exact local solves), so their rankings are not evidence.
