# #668 Q4: the Schwarz → coarse climb rule

**Answer.** Main's Staleness (4, 0.7), the rule Diagonal → Schwarz already uses, is the best of
the rules tried for the second climb. No new rule type is needed. Whether the two climbs get
separate config slots with the same default is a design choice; the numbers do not ask for
different values.

Setup: flat-fill candidate from Q3; within's LSMR, tol 1e-8. Real handoffs: Schwarz with the
rule, then on `Escalated` the coarse map from the iterate, as main's ladder resumes; the coarse
build counts only when the run climbed. 250k and 1M run every rule as a real handoff. 4M is
replayed on recorded Schwarz histories. The replay matches every real firing iteration exactly,
and its regret is an upper bound, because it charges the coarse rung's iterations from the start.
Logs: `q4.log` (handoffs, histories in the run's `q4h/`), `q4c.log` (coarse from the start, timed
alone), `q4_replay.out`.

Regret = total solve time / min(Schwarz alone, coarse build + coarse from the start).

## Cells (worst regret; real handoffs at 250k / 1M, replay at 4M)

| rule | worst real | worst replayed | climbs on sorted et? |
|---|---|---|---|
| **stale 4, 0.7 (main)** | **1.17** (m001 ns 250k) | **1.26** (m05 et 250k, real 1.15) | no |
| stale 2 / 3, 0.7 (replay) | – | 1.25 / 1.26 | no |
| stale 3 / 4, 0.5 (replay) | – | 3.8 | **yes**, 3.3–3.8× |
| stale 8, 0.8 | 1.45 | 1.49 | no |
| stale 16, 0.9 | 1.81 | 1.84 | no |
| stale 32, 0.95 | 2.02 | 2.34 | no |
| projected remainder 10, 50 | 1.43 | 1.48 | no |
| projected remainder 10 / 20, 100 | 1.73 / 1.88 | 1.77 / 1.91 | no |
| projected remainder 20, 200 | 1.95 | 3.18 | no |

- Main's rule fires at iteration 9–13 on every cell that pays, at every size: it does not drift
  with n. It never fires on sorted et (26–30 iterations).
- No rule meets the design's 1.1 bar. The floor is the cost of the Schwarz iterations a rule
  needs to see before it climbs, against a coarse rung that solves mobility 0.001 in 1 iteration:
  about 10 Schwarz iterations cost 12–20% of that solve. Firing earlier gains little (window 2:
  1.14–1.16 instead of 1.17–1.20). A lower threshold climbs on sorted et.
- Wider windows and the projected remainder climb later and lose 30–100%. LSMR's early rate is
  slow on every cell, so a projection from it does not separate the cells better than
  contraction does.

## Hard cases (37, 20k rows)

Main's rule climbs on 29. Every run certifies (or returns `ZeroRhs`).

| case | Schwarz alone | coarse from the start | main's rule |
|---|---|---|---|
| disconnected (3) | 17–18 | 1 | 17–18, no climb |
| duplicate columns, extreme scales, k13, one column, mixed batch (21) | 173–186 | 136–150 | within ±3 of coarse from the start |
| duplicate columns c3 | 138 | 90 | **149** |
| near-shared tight (3) | 91–94 | 89–93 | 89–92 |
| weighted spread (3) | 5234–7256 | 1156–1423 | 1224 / 1408 / 1237 |

Main's rule exceeds both arms on one case, duplicate columns c3: 149 iterations against 138 and
90, at 20k rows. Stale (8, 0.8) and remainder (10, 50) exceed both on none; the other rules on
10–22. That is the one point against main's rule, and it is worth 11 iterations on 20k rows.

## Learned on the way

- The design's premise was wrong: main's rule does not climb on sorted et. That cell converges
  without four contractions above 0.7 in a row.
- The first replay was wrong. The harness timed coarse from the start after the handoff runs,
  so its time included them. The fix is in the harness, and `q4c.log` reruns those timings
  alone.

## Corrections (audit of #668)

- Weighted spread does not land within ±3 iterations of coarse from the start: 1224 / 1408 / 1237
  against 1156 / 1420 / 1423, and its counts move by up to ~33 iterations between identical runs.
- The remainder and wider windows lose 43–102% (real), not 30–100%.
- 32 hard cases certify; 5 return a zero right-hand side.
- The stale (2–3, 0.7) and (3–4, 0.5) rows come from an ad hoc replay with `q4_replay.py`, not
  from `q4_replay.out`.
