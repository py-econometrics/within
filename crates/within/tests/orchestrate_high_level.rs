use within::{solve, Channel, CoefficientAddress};

#[path = "common/orchestrate_helpers.rs"]
mod common;

#[test]
fn a_solve_returns_a_solution_for_each_response() {
    let categories = common::test_categories_array();
    let (y1, y2) = ([1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0]);
    let empty: [&[f64]; 0] = [];
    let result = solve(categories.view(), empty, None, None, None).expect("no response");
    assert!(result.solutions.is_empty());

    let result = solve(categories.view(), [&y1, &y2], None, None, None).expect("solve");
    assert_eq!(result.solutions.len(), 2);
    for (solution, y) in result.solutions.iter().zip([y1, y2]) {
        assert!(solution.converged && solution.residual.is_finite() && solution.time_solve >= 0.0);
        assert_eq!(solution.x.len(), result.layout.n_dofs());
        for (row, (y, demeaned)) in y.iter().zip(&solution.demeaned).enumerate() {
            let level = |term| CoefficientAddress {
                channel: Channel { term, column: 0 },
                level: categories[[row, term]],
            };
            let at = |term| result.layout.index(level(term)).expect("observed");
            let fitted = solution.x[at(0)] + solution.x[at(1)];
            assert!((y - fitted - demeaned).abs() < 1e-10);
        }
    }
    // The solver's build counts as setup; dropped, it would read as exactly 0.
    assert!(result.time_setup > 0.0 && result.time_setup <= result.time_total);
}
