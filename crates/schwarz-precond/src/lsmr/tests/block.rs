//! Several columns together: each gets what `mlsmr` promises for it.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use inflight::parallel::testing::assert_pool_independent;
use rstest::rstest;

use super::determinism::fingerprint;
use crate::lsmr::fixtures::{
    consistent_rhs, in_scope, jacobi, lsmr, mlsmr, noise, normal_equation_residual, residual,
    scaled, single, DenseOp, DiagOp, FixedIterations,
};
use crate::lsmr::{
    invalid_input, packing, together, vec_norm, Column, EscalationHandler, EscalationPolicy,
    IdentityOp, Iteration, LsmrResult, LsmrStopReason, MlsmrOptions, Progress, RightHandSide,
};
use crate::{MemStack, Operator, Pack, PackMut, SolveError};

const TOL: f64 = 1e-10;

pub(super) fn dense() -> DenseOp {
    scaled(60, 20, 0.7, 1)
}

pub(super) fn columns(count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|j| (0..60).map(noise(2 + j)).collect())
        .collect()
}

pub(super) const OPTIONS: MlsmrOptions<'static> = MlsmrOptions::new(TOL, 200);

fn assert_solved(op: &DenseOp, b: &[f64], result: &LsmrResult) {
    assert!(result.converged(), "{:?}", result.stop_reason);
    let r = result.true_residual.as_ref().expect("an audited stop");
    let own = residual(op, &result.x, b);
    assert_eq!(r, &own, "the residual is not the column's own");
    let gradient = normal_equation_residual(op, &result.x, b);
    assert!(gradient <= 10.0 * TOL * vec_norm(b), "{gradient:e}");
}

/// The part of `b` outside the range, plus `small` times one inside: a gradient that small.
fn nearly_solved(op: &DenseOp, b: &[f64], small: f64) -> Vec<f64> {
    let m = jacobi(op);
    let solved = single(op, b, &m, None, MlsmrOptions::new(1e-15, 200)).unwrap();
    let x: Vec<f64> = solved.x.iter().map(|x| x - small).collect();
    residual(op, &x, b)
}

/// Cold and warm columns side by side, in blocks of any width and more than one, in fewer steps
/// than alone, and with the same bits in any pool.
#[rstest]
fn every_column_is_solved(#[values(1, 2, 3, 5, 8, 11)] count: usize) {
    let op = dense();
    let m = jacobi(&op);
    let bs = columns(count);
    let start = vec![0.5; 20];
    let rhs: Vec<_> = (bs.iter().enumerate())
        .map(|(j, b)| RightHandSide {
            start: (j % 3 == 1).then(|| (&start).into()),
            ..RightHandSide::new(b)
        })
        .collect();
    let results = mlsmr(&op, rhs.clone(), &m, OPTIONS).unwrap();
    assert_eq!(results.len(), count);
    for ((b, rhs), result) in bs.iter().zip(&rhs).zip(&results) {
        assert_solved(&op, b, result);
        let alone = single(&op, b, &m, rhs.start.as_deref(), OPTIONS).unwrap();
        assert!(result.iterations < alone.iterations || count == 1);
    }
    assert_pool_independent(|| {
        let results = mlsmr(&op, rhs.clone(), &m, OPTIONS).unwrap();
        results.iter().map(fingerprint).collect::<Vec<_>>()
    });
}

/// What a block cannot tell apart or has no gradient for goes on alone: a zero and an exactly
/// solved column, a multiple, and one whose gradient hides below `√ε` beside the others'. The last
/// gets from the block nothing it could mistake for its own.
#[test]
fn a_column_the_block_leaves_ends_as_it_does_alone() {
    let op = dense();
    let m = jacobi(&op);
    let [b, other] = columns(2).try_into().unwrap();
    let ax = consistent_rhs(&op, &[1.0; 20]);
    let (zero, twice) = (vec![0.0; 60], b.iter().map(|b| 2.0 * b).collect::<Vec<_>>());
    let nearly = nearly_solved(&op, &other, 1e-9);
    let exact = RightHandSide::new(&ax).with_start(&[1.0; 20]);
    let rhs = [
        RightHandSide::new(&b),
        RightHandSide::new(&zero),
        exact,
        RightHandSide::new(&twice),
        RightHandSide::new(&nearly),
    ];
    let results = mlsmr(&op, rhs.to_vec(), &m, OPTIONS).unwrap();
    let stops = [1, 2].map(|j| results[j].stop_reason);
    assert_eq!(
        stops,
        [LsmrStopReason::ZeroRhs, LsmrStopReason::WarmStartExact]
    );
    for j in [0, 3, 4] {
        assert_solved(&op, &rhs[j].b, &results[j]);
    }
    let alone = single(&op, &nearly, &m, None, OPTIONS).unwrap();
    assert_eq!(fingerprint(&results[4]), fingerprint(&alone));
}

/// Together the columns overflow, though none does alone; the failed block costs them no iterations.
#[test]
fn an_error_of_the_block_is_no_columns() {
    let (op, m) = (dense(), IdentityOp { n: 20 });
    let huge = |b: Vec<f64>| b.iter().map(|b| b * 1e305).collect::<Vec<_>>();
    let rhs = columns(3).into_iter().map(huge).map(|b| {
        let alone = lsmr(&op, &b, TOL, 200, None).unwrap();
        RightHandSide {
            before: 200 - alone.iterations,
            ..RightHandSide::new(b)
        }
    });
    let results = mlsmr(&op, rhs.collect(), &m, OPTIONS).unwrap();
    assert!(results.iter().all(LsmrResult::converged));
}

/// A rule hears each iteration of each column once, and ends only the one it names a stop for.
#[test]
fn a_rule_ends_its_own_column() {
    let op = dense();
    let bs = columns(3);
    let heard = Mutex::new(vec![Vec::new(); 3]);
    let rule = |at: &Iteration| {
        heard.lock().unwrap()[at.response].push(at.iteration);
        (at.response == 1 && at.iteration == 3).then_some("third")
    };
    let options = MlsmrOptions {
        rule: Some(&rule),
        ..OPTIONS
    };
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let results = mlsmr(&op, rhs, &jacobi(&op), options).unwrap();
    for j in [0, 2] {
        assert_solved(&op, &bs[j], &results[j]);
    }
    assert_eq!(results[1].stop_reason, LsmrStopReason::Rule("third"));
    for (result, heard) in results.iter().zip(heard.into_inner().unwrap()) {
        assert!(heard.into_iter().eq(1..=result.iterations));
    }
}

/// The n-th handler asks once, at the n-th of these iterations.
struct InTurn(&'static [usize], AtomicUsize);

struct Once(usize);

impl EscalationPolicy for InTurn {
    fn handler(&self) -> Box<dyn EscalationHandler> {
        let at = self.0.get(self.1.fetch_add(1, Relaxed));
        Box::new(Once(at.copied().unwrap_or(usize::MAX)))
    }
}

impl EscalationHandler for Once {
    fn should_escalate(&mut self, progress: Progress) -> bool {
        progress.iteration == self.0
    }
}

/// The block goes on until the last of its columns has asked, whenever the others did, and one that
/// solves itself does not hold it.
#[test]
fn a_block_escalates_once_every_column_left_has_asked() {
    let op = dense();
    let mut bs = columns(4);
    bs[3].fill(0.0);
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let policy = InTurn(&[3, 2, 4], AtomicUsize::new(0));
    let options = MlsmrOptions {
        escalation: Some(&policy),
        ..OPTIONS
    };
    let results = mlsmr(&op, rhs, &jacobi(&op), options).unwrap();
    let stops = [0, 1, 2, 3].map(|j| (results[j].stop_reason, results[j].iterations));
    let escalated = (LsmrStopReason::Escalated, 4);
    let zero = (LsmrStopReason::ZeroRhs, 0);
    assert_eq!(stops, [escalated, escalated, escalated, zero]);
    // The next preconditioner goes on with the columns left.
    let left: Vec<_> = (results.into_iter())
        .filter_map(LsmrResult::resume)
        .collect();
    assert_eq!(left.len(), 3);
    let results = mlsmr(&op, left, &jacobi(&op), OPTIONS).unwrap();
    for (b, result) in bs.iter().zip(&results) {
        assert_solved(&op, b, result);
        assert!(result.iterations > 4);
    }
}

/// Under a metric that reads low the block's audits refute stops: those columns go on from the `x`
/// measured.
#[test]
fn a_refuted_column_goes_on_alone() {
    let op = dense();
    let m = DiagOp((0..20).map(|i| 0.03f64.powi(i % 3)).collect());
    let bs = columns(3);
    let mut block =
        [0, 1, 2].map(|j| Column::new(&op, j, RightHandSide::new(&bs[j]), TOL).unwrap());
    in_scope(|scope| together(&op, &m, &mut block, OPTIONS, scope)).unwrap();
    for (b, mut column) in bs.iter().zip(block).take(2) {
        assert!(column.done.is_none() && column.iterations > 0);
        let left = normal_equation_residual(&op, column.x().unwrap(), b);
        assert!(left < 1e-6 * vec_norm(b), "{left:e}");
        let result = in_scope(|scope| column.rest(&op, &m, OPTIONS, scope)).unwrap();
        assert_solved(&op, b, &result);
    }
}

/// `M⁻¹ = diag(0, 1)` never mends an error the block left in the first entry, and a huge one overflows:
/// the column goes back to its start, as where only that error shows `M⁻¹ = diag(−1, 1)` indefinite.
/// After a false convergence it keeps the block's `x` where the budget does not reach.
#[test]
fn a_column_the_block_misleads_starts_over() {
    let op = IdentityOp { n: 2 };
    let (b, solved) = ([0.0, 1.0], [0.0, 1.0]);
    let off = [1.0, 1.0];
    for (first, left, maxiter, ends) in [
        (0.0, off, 10, solved),
        (0.0, off, 1, off),
        (0.0, [f64::MAX; 2], 10, solved),
        (-1.0, off, 10, solved),
    ] {
        let m = DiagOp(vec![first, 1.0]);
        let options = MlsmrOptions::new(TOL, maxiter);
        let mut column = Column::new(&op, 0, RightHandSide::new(&b), TOL).unwrap();
        (column.iterations, column.measured) = (1, Some(left.to_vec()));
        let result = in_scope(|scope| column.rest(&op, &m, options, scope)).unwrap();
        assert_eq!(&result.x[..], &ends[..]);
        assert_eq!(result.converged(), ends == solved);
        assert!(result.converged() || result.stop_reason == LsmrStopReason::MaxIterations);
    }
}

/// One that starts over may stall like any other, and is then the next preconditioner's, or end by a
/// rule.
#[rstest]
#[case::escalation(MlsmrOptions { escalation: Some(&FixedIterations(1)), ..OPTIONS }, LsmrStopReason::Escalated)]
#[case::rule(MlsmrOptions { rule: Some(&|_| Some("rule")), ..OPTIONS }, LsmrStopReason::Rule("rule"))]
fn a_column_that_starts_over_may_stop(
    #[case] options: MlsmrOptions,
    #[case] stop_reason: LsmrStopReason,
) {
    let (op, m) = (IdentityOp { n: 3 }, DiagOp(vec![0.0, 1.0, 0.5]));
    let rhs = RightHandSide::new(&[0.0, 1.0, 1.0]);
    let mut column = Column::new(&op, 0, rhs, TOL).unwrap();
    (column.iterations, column.measured) = (1, Some(vec![1.0; 3]));
    let result = in_scope(|scope| column.rest(&op, &m, options, scope)).unwrap();
    assert_eq!(result.stop_reason, stop_reason);
    assert_eq!(
        result.x[0], 0.0,
        "from its start, not from where it was misled"
    );
}

/// Each column keeps to what earlier calls left of its budget, and reports relative to its own `‖Âᵀb‖`.
#[test]
fn a_column_has_the_budget_it_has_left() {
    let op = dense();
    let m = jacobi(&op);
    let bs = columns(3);
    let mut rhs = bs.iter().map(RightHandSide::new).collect::<Vec<_>>();
    (rhs[0].before, rhs[1].before) = (200, 198);
    rhs[0].start = Some((&[0.5; 20]).into());
    let results = mlsmr(&op, rhs, &m, OPTIONS).unwrap();
    for j in [0, 1] {
        assert_eq!(results[j].stop_reason, LsmrStopReason::MaxIterations);
        assert_eq!(results[j].iterations, 200);
    }
    assert_solved(&op, &bs[2], &results[2]);
    let start = Some(&[0.5; 20][..]);
    let alone = single(&op, &bs[0], &m, start, MlsmrOptions::new(TOL, 0)).unwrap();
    let ratio = results[0].normal_eq_residual / alone.normal_eq_residual;
    assert!((ratio - 1.0).abs() < 1e-12, "{ratio}");
}

/// A step the block refuses costs its columns no iteration: beside the second's scale the first's
/// direction is too small.
#[test]
fn a_refused_step_is_not_charged() {
    let op = DiagOp(vec![1.0, 1.0, 1e10]);
    let m = IdentityOp { n: 3 };
    let mut rhs = vec![
        RightHandSide::new(&[1.0, 0.0, 0.0]),
        RightHandSide::new(&[0.0, 1.0, 1e-10]),
    ];
    rhs[0].before = 199;
    let results = mlsmr(&op, rhs, &m, MlsmrOptions::new(1e-12, 200)).unwrap();
    assert_eq!(results[0].x, [1.0, 0.0, 0.0]);
}

/// Together the columns show the metric indefinite, as rounding may a singular one; alone they solve.
#[test]
fn a_metric_indefinite_in_the_block_alone_fails_no_column() {
    let (op, m) = (IdentityOp { n: 3 }, DiagOp(vec![1.0, 1.0, -1.0]));
    let mut rhs = vec![
        RightHandSide::new(&[1.2, 0.0, 1.0]),
        RightHandSide::new(&[0.0, 1.2, 1.0]),
    ];
    rhs.iter_mut().for_each(|rhs| rhs.before = 200);
    let one = mlsmr(&op, rhs[..1].to_vec(), &m, OPTIONS).unwrap();
    let both = mlsmr(&op, rhs, &m, OPTIONS).unwrap();
    assert_eq!(fingerprint(&both[0]), fingerprint(&one[0]));
}

/// An error a column has alone too is the call's, and names it.
#[test]
fn an_error_of_a_column_names_it() {
    let (op, m) = (IdentityOp { n: 3 }, DiagOp(vec![1.0, 1.0, -1.0]));
    let rhs = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let rhs = rhs.iter().map(RightHandSide::new).collect();
    let error = mlsmr(&op, rhs, &m, OPTIONS).unwrap_err().to_string();
    assert!(error.contains("indefinite: right-hand side 1"), "{error}");
}

/// Refuses packs.
struct OneAtATime;

impl Operator for OneAtATime {
    fn nrows(&self) -> usize {
        20
    }
    fn ncols(&self) -> usize {
        20
    }
    fn apply_with(&self, x: Pack, y: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        if x.width() > 1 {
            return Err(invalid_input("one column at a time".into()));
        }
        y.into_flat().copy_from_slice(x.as_flat());
        Ok(())
    }
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_with(x, y, stack)
    }
}

/// What an operator refuses is no trouble with a column's numbers: the call ends, and blames none.
#[test]
fn an_error_of_an_operator_ends_the_call() {
    let bs = columns(2);
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let error = mlsmr(&dense(), rhs, &OneAtATime, OPTIONS).unwrap_err();
    assert_eq!(error, invalid_input("one column at a time".into()));
}

/// Two steps use the space up, and what deflation dropped the estimate does not show: the columns
/// leave with most of their budget.
#[test]
fn a_block_out_of_space_leaves_its_columns_their_budget() {
    let op = scaled(8, 8, 0.03, 3);
    let bs = [20, 21, 22, 23].map(|seed| (0..8).map(noise(seed)).collect::<Vec<_>>());
    let rhs = bs.iter().map(RightHandSide::new).collect();
    let results = mlsmr(&op, rhs, &IdentityOp { n: 8 }, OPTIONS).unwrap();
    assert!(results.iter().all(|r| r.converged() && r.iterations < 100));
}

/// Few rows make blocks narrower and more, down to columns alone.
#[rstest]
#[case::few_rows(32_767, [1, 1, 2, 4, 8])]
#[case::more(32_768, [1, 3, 4, 4, 8])]
#[case::many(262_144, [1, 3, 8, 8, 8])]
fn blocks_are_as_wide_as_the_rows_allow(#[case] rows: usize, #[case] widths: [usize; 5]) {
    let widest = |columns| packing(rows, columns).packs(columns).next().unwrap().0;
    assert_eq!([1, 3, 8, 16, 32].map(widest), widths);
}

/// No right-hand side is no work, and an error names the one refused, by its first place if resumed.
#[test]
fn any_number_of_columns_is_checked_first() {
    let op = dense();
    let solve = |rhs| mlsmr(&op, rhs, &IdentityOp { n: 20 }, OPTIONS);
    assert!(solve(vec![]).unwrap().is_empty());
    let [good, mut bad] = columns(2).try_into().unwrap();
    bad[7] = f64::NAN;
    for (response, named) in [
        (None, "right-hand side 1: "),
        (Some(5), "right-hand side 5: "),
    ] {
        let mut bad = RightHandSide::new(&bad);
        bad.response = response;
        let error = solve(vec![RightHandSide::new(&good), bad]).unwrap_err();
        assert!(
            error.to_string().contains(&format!("{named}entry 7")),
            "{error}"
        );
    }
}
