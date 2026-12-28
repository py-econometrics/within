//! What an iteration's listener gets: the run's own iterate, whether or not it keeps the event.
use inflight::Collect;
use rstest::rstest;

use crate::lsmr::fixtures::{jacobi, noise, residual, scaled, DenseOp};
use crate::lsmr::{mlsmr, vec_norm, IdentityOp, MlsmrOptions, RightHandSide};
use crate::{Control, Iteration, Lsmr, LsmrEvent};

/// Keeps every iteration, so the run copies its vectors at each step.
fn kept() -> Collect<Iteration, fn(&LsmrEvent) -> Option<Iteration>> {
    Collect::new(|event| match event {
        LsmrEvent::Iteration(state) => Some(state.clone()),
        _ => None,
    })
}

#[rstest]
fn a_kept_iteration_is_the_runs_iterate(
    #[values(1, 3)] count: usize,
    #[values(false, true)] warm: bool,
) {
    let op = scaled(60, 20, 0.7, 1);
    let m = jacobi(&op);
    let bs: Vec<Vec<f64>> = (0..count)
        .map(|j| (0..60).map(noise(2 + j)).collect())
        .collect();
    let start = [0.5; 20];
    let run = |control: Control<'_, Lsmr>| {
        let column = |b| match warm {
            true => RightHandSide::new(b).with_start(&start[..]),
            false => RightHandSide::new(b),
        };
        let columns = bs.iter().map(column).collect();
        mlsmr(&op, columns, &m, MlsmrOptions::new(1e-10, 200), control).expect("solve")
    };
    let kept = kept();
    let (plain, heard) = (run(Control::default()), run(Control::listening(&kept)));
    let kept = kept.into_inner();
    for (j, (plain, heard)) in plain.iter().zip(&heard).enumerate() {
        assert!(heard.converged());
        assert_eq!(plain.x, heard.x, "a listener changes no bit");
        let own: Vec<&Iteration> = kept.iter().filter(|state| state.column == j).collect();
        let counted: Vec<usize> = own.iter().map(|state| state.iteration).collect();
        assert_eq!(counted, Vec::from_iter(1..=heard.iterations));
        assert_eq!(own.last().expect("iterated").x(), heard.x);
        for state in own {
            let measured = vec_norm(&residual(&op, &state.x(), &bs[j]));
            let gap = (measured - state.residual_norm).abs();
            assert!(gap <= 1e-8 * measured, "{state:?}: measured {measured:e}");
        }
    }
}

/// The second iteration ends at a zero pivot: it counts, and has no iterate to hear.
#[test]
fn an_iteration_that_breaks_down_is_counted_but_not_heard() {
    let kept = kept();
    let rhs = vec![RightHandSide::new(&[1.0, 0.0])];
    let eps = f64::from_bits(1);
    let (rows, cols, data) = (2, 2, vec![eps, 0.0, 0.75, 0.46875]);
    let (op, m) = (DenseOp { rows, cols, data }, IdentityOp { n: 2 });
    let control = Control::listening(&kept);
    let results = mlsmr(&op, rhs, &m, MlsmrOptions::new(0.0, 2), control).unwrap();
    assert_eq!(results[0].iterations, 2);
    let heard: Vec<usize> = kept.into_inner().iter().map(|i| i.iteration).collect();
    assert_eq!(heard, [1]);
}

/// Columns that overflow together go on alone, each from its first iteration.
#[test]
fn iterations_start_again_after_a_block_overflows() {
    let (op, m) = (scaled(60, 20, 0.7, 1), IdentityOp { n: 20 });
    let huge = |j: usize| (0..60).map(noise(2 + j)).map(|b| b * 1e305);
    let bs: Vec<Vec<f64>> = (0..3).map(|j| huge(j).collect()).collect();
    let (kept, columns) = (kept(), bs.iter().map(RightHandSide::new).collect());
    let control = Control::listening(&kept);
    let results = mlsmr(&op, columns, &m, MlsmrOptions::new(1e-10, 200), control).unwrap();
    let kept = kept.into_inner();
    for (j, result) in results.iter().enumerate() {
        let own = kept.iter().filter(|state| state.column == j);
        let heard: Vec<usize> = own.map(|state| state.iteration).collect();
        let alone = heard.len() - result.iterations;
        assert!(alone > 0, "heard together: {heard:?}");
        assert_eq!(heard[..alone], Vec::from_iter(1..=alone));
        assert_eq!(heard[alone..], Vec::from_iter(1..=result.iterations));
    }
}
