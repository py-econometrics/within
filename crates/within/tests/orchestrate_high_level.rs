use within::solve;

#[path = "common/orchestrate_helpers.rs"]
mod common;
use common::quiet;

#[test]
fn a_solve_returns_a_solution_for_each_response() {
    let categories = common::test_categories_array();
    let (y1, y2) = ([1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0]);
    let empty: [&[f64]; 0] = [];
    let result = solve(categories.view(), empty, None, None, None, quiet()).expect("no response");
    assert!(result.solutions.is_empty());

    let result = solve(categories.view(), [&y1, &y2], None, None, None, quiet()).expect("solve");
    common::assert_demeaned_is_residual(categories.view(), &[&y1, &y2], &result, 1e-10);
    for solution in &result.solutions {
        assert!(solution.converged && solution.residual.is_finite() && solution.time_solve >= 0.0);
        assert_eq!(solution.x.len(), result.layout.n_dofs());
    }
    // The solver's build counts as setup; dropped, it would read as exactly 0.
    assert!(result.time_setup > 0.0 && result.time_setup <= result.time_total);
}
