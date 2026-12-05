# #668 Q4: the Schwarz → coarse climb rule (design)

The default `Adaptive` ladder is Diagonal → Schwarz → Schwarz + coarse. The issue's owner decided
on two rules: the Diagonal → Schwarz rule stays as it is, and the Schwarz → coarse climb gets its
own rule. Q4 chooses that rule.

## What the rule must do

Climb where the coarse rung pays, and stay on Schwarz where it does not. From Q1 at 1M (within's
LSMR, 5 rounds, total = build + solve):

| cell | Schwarz its | Schwarz total s | coarse from the start: its, total s | climb pays? |
|---|---|---|---|---|
| mob 0.001 ns | 1256 | 7.67 | 1, 0.53 | yes, 14× |
| mob 0.001 et | 109 | 0.86 | 1, 0.49 | yes, 1.8× |
| mob 0.05 ns | 2509 | 16.12 | 65, 1.20 | yes, 13× |
| mob 0.05 et | 234 | 1.72 | 57, 1.05 | yes, 1.6× |
| sorted ns | 510 | 6.52 | 201, 3.99 | yes, 1.6× |
| sorted et | 28 | 0.64 | 28, 1.11 | **no**, 0.58× |

The coarse build in units of Schwarz iterations, B = (coarse build s) / (Schwarz solve s per
iteration), is **44–62 on every cell** (52, 47, 62, 56, 45, 44). Both costs are linear in n, so B
does not depend on size. That is the scale the rule can work in. One coarse iteration costs
1.2–1.4× a Schwarz iteration.

Constraints from main:
- **Deterministic.** Solves return the same bits in every pool. A rule that reads wall time would
  climb on some runs and not on others. The rule reads only what `EscalationHandler` gets
  (`Progress`: iteration, relative normal-equation residual), plus constants fixed when the
  policy is built (tol).
- **Decline-safe.** As on `land/619-8-climb`, a coarse build that declines leaves LSMR on Schwarz
  with its Krylov space, and the rule disarms.
- **Batches.** The ladder builds a rung once, for whichever solve stalls first, and later
  right-hand sides reuse it. A rule tuned for one solve undercounts what a climb saves in a batch.
  The first version decides per solve. The batch case is measured (batch of 8), not modelled.

## Candidates

- **A. Main's Staleness (4, 0.7)**, the rule `land/619-8-climb` used for both climbs. It fires
  on runs that converge in 50 iterations, so expect it to climb on sorted et and pay its 0.47 s.
  This is the baseline.
- **B. Staleness, swept:** window 4–32, threshold 0.7–0.95. It is cheap to replay. It cannot know
  how far the run still has to go, only that progress is slow now.
- **C. Projected remainder.** After at least W iterations, estimate the rate q (decades gained per
  iteration over the last W) and the remaining iterations R̂ = log10(r_k / tol) / q. Climb when
  R̂ > θ·B, with B = 50 and θ ≈ 2 to cover the coarse rung's own iterations. It is scale-free and
  deterministic, and it says why it climbs: finishing on Schwarz is projected to cost more than
  building the coarse rung and finishing there. Risk: LSMR's rate often improves late, so an
  early projection overestimates R̂. W and θ are the guards.
- **D. C with B from counts.** B estimated per system from work counts known before the build
  (Schwarz apply nnz against the coarse build's expected work). Only if C's constant B fails on
  some cell; the 44–62 spread suggests it will not.

The contract's stall (C1: less than one decade gained over the second half of a run) is a failure
criterion, not a climb rule. It fires far too late to be one.

## Evaluation

1. **Record.** For each cell at 250k / 1M / 4M and the 37 hard cases, run Schwarz alone with a
   recording policy (it logs `Progress` every iteration and never fires), and coarse from the
   start. Both run in the spike's within-LSMR path at tol 1e-8.
2. **Replay.** For each rule and parameter set, find the firing iteration k* on each Schwarz
   history. Model total = k*·t_S + build + K_C·t_C, with K_C the coarse-from-start iterations
   (an upper bound, since the handoff resumes from the iterate).
3. **Confirm.** For the two best rules, run real handoffs in the spike. Run Schwarz with the rule
   as the escalation policy. On `Escalated`, build the coarse space and continue with
   `mlsmr(start = x)`, as main's ladder does. Five rounds at 1M, one at 250k / 4M, and a batch of
   8 at 1M.
4. **Decide.** Regret = total / min(Schwarz alone, coarse from the start), per cell. A rule
   passes if:
   - regret ≤ 1.1 on every cell;
   - it never climbs on sorted et;
   - every hard case still certifies (C1), and none takes more iterations than Schwarz alone;
   - k* does not drift with n on any cell (the rule is scale-free).

   Among passing rules, prefer the one with fewer parameters.

## Harness work (spike, no within changes)

- A `Record` escalation policy that writes (iteration, residual) to a side file and never fires.
- A `HANDOFF=<rule>` mode in `within_lsmr`: Schwarz with the rule; on `Escalated`, the coarse
  build, then `mlsmr` from the returned iterate. Time and iterations are reported per phase.
- `q4_replay.py`, which reads the histories and sweeps rules B and C.

## What a landing would change in within (for the record, not built here)

- `Current.stall` is `Option<&Staleness>`. A second rule needs a rule type per rung (an enum
  `Climb { Staleness, Remainder { w, theta, b } }`, or `&dyn EscalationPolicy`) in
  `PreconditionerConfig::rungs()` and on the wire (`Map` is append-only, and the user already
  accepted a wire change).
- Rule C's policy needs the run's tol at handler creation. The ladder has `LsmrOptions` there.
