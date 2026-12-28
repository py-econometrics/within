//! What an iteration's listener gets: the run's own iterate, whether or not it keeps the event.
use std::sync::Mutex;

use inflight::{Control, Level, Listen};
use rstest::rstest;

use crate::lsmr::fixtures::{jacobi, noise, residual, scaled};
use crate::lsmr::{block_mlsmr_with, vec_norm, RightHandSide};
use crate::{Iteration, Lsmr, LsmrEvent};

/// Keeps every iteration's event, so the run copies its vectors at each step.
#[derive(Default)]
struct Kept(Mutex<Vec<Iteration>>);

impl Listen<Lsmr> for Kept {
    fn hears(&self, _: Level) -> bool {
        true
    }
    fn event(&self, _: Level, event: &LsmrEvent) {
        if let LsmrEvent::Iteration(state) = event {
            self.0.lock().unwrap().push(state.clone());
        }
    }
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
        let columns = bs.iter().map(|b| RightHandSide {
            b: b.into(),
            start: warm.then_some(&start[..]),
            maxiter: 200,
        });
        block_mlsmr_with(&op, columns.collect(), &m, 1e-10, None, control).expect("solve")
    };
    let kept = Kept::default();
    let (plain, heard) = (run(Control::default()), run(Control::listening(&kept)));
    let kept = kept.0.into_inner().unwrap();
    for (j, (plain, heard)) in plain.iter().zip(&heard).enumerate() {
        assert!(heard.converged());
        assert_eq!(plain.x, heard.x, "a listener changes no bit");
        let own: Vec<&Iteration> = kept.iter().filter(|state| state.column == j).collect();
        let counted: Vec<usize> = own.iter().map(|state| state.iteration).collect();
        assert_eq!(counted, Vec::from_iter(1..=heard.iterations));
        assert_eq!(own.last().expect("iterated").x(), heard.x);
        for state in own {
            let measured = vec_norm(&residual(&op, &state.x(), &bs[j]));
            let gap = (measured - state.residual).abs();
            assert!(gap <= 1e-8 * measured, "{state:?}: measured {measured:e}");
        }
    }
}
