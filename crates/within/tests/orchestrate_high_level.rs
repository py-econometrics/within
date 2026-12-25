use within::{solve_batch, LsmrOptions, PreconditionerConfig};

#[path = "common/orchestrate_helpers.rs"]
mod common;

#[test]
fn test_batch_result_accessors() {
    let categories = common::test_categories_array();
    let y1 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let y2 = vec![5.0, 4.0, 3.0, 2.0, 1.0];

    let params = LsmrOptions::default();
    let precond = PreconditionerConfig::default();

    let batch =
        solve_batch(categories.view(), &[&y1, &y2], None, &params, &precond).expect("solve batch");

    // n_rhs
    assert_eq!(batch.converged.len(), 2);

    // x_all length
    let n_dofs = batch.x(0).len();
    assert_eq!(batch.x.len(), 2 * n_dofs);

    // demeaned accessor
    let n_obs = 5;
    assert_eq!(batch.demeaned(0).len(), n_obs);
    assert_eq!(batch.demeaned(1).len(), n_obs);
    assert_eq!(batch.demeaned.len(), 2 * n_obs);

    // converged
    assert_eq!(batch.converged.len(), 2);
    assert!(batch.converged.iter().all(|&c| c));

    // iterations
    assert_eq!(batch.iterations.len(), 2);

    // residual
    assert_eq!(batch.residual.len(), 2);
    assert!(batch.residual.iter().all(|&r| r.is_finite() && r >= 0.0));

    // time_solve
    assert_eq!(batch.time_solve.len(), 2);
    assert!(batch.time_solve.iter().all(|&t| t >= 0.0));

    // The free solve_batch folds the shared preconditioner build into
    // time_setup; a dropped build cost would read as exactly 0.
    assert!(batch.time_setup > 0.0);
    assert!(batch.time_setup <= batch.time_total);

    // time_total
    assert!(batch.time_total >= 0.0);

    // All values finite
    assert!(batch.x.iter().all(|v| v.is_finite()));
    assert!(batch.demeaned.iter().all(|v| v.is_finite()));
}
