//! What a Schwarz build counts: its pair blocks' vertices, stated as the build opens and moved
//! by approx-chol's own counts, so a bar moves inside one large factorization.

use std::sync::Mutex;

use inflight::{Control, Tally};
use within::{Solver, Step};

#[path = "common/orchestrate_helpers.rs"]
mod common;

/// Workers by firm by year: every worker in every year, a firm per observation.
fn panel(workers: u32, firms: u32, years: u32) -> ndarray::Array2<u32> {
    let rows = (workers * years) as usize;
    ndarray::Array2::from_shape_fn((rows, 3), |(row, term)| {
        let (worker, year) = (row as u32 / years, row as u32 % years);
        match term {
            0 => worker,
            1 => (worker * 7 + year * 13) % firms,
            _ => year,
        }
    })
}

#[test]
fn a_schwarz_setup_counts_its_blocks_vertices_and_moves_inside_a_block() {
    let (workers, firms, years) = (4000, 500, 8);
    let categories = panel(workers, firms, years);
    let seen = Mutex::new(Vec::new());
    let tally =
        Tally::<Step>::new().on_progress(|done, total| seen.lock().unwrap().push((done, total)));
    Solver::new_with(
        categories.view(),
        None,
        common::additive(),
        Control::listening(&tally),
    )
    .expect("setup");
    let seen = seen.into_inner().unwrap();

    // The workers are eliminated. The firm-year block is kept whole: its graph's vertices for its
    // reduction and again for its factor. Each block with the workers is a complement onto the
    // other term: its graph's vertices for its reduction and for its forming, the other term's
    // for its factor.
    let kept = 2 * (firms + years);
    let onto = |term: u32| 2 * (workers + term) + term;
    let total = u64::from(kept + onto(firms) + onto(years));
    assert_eq!(seen.first(), Some(&(0, Some(total))), "stated as it opens");
    assert_eq!(seen.last(), Some(&(total, Some(total))), "whole at the end");
    assert!(seen.iter().all(|&(_, stated)| stated == Some(total)));
    assert!(seen.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    // Three blocks and eight calls: more steps than either means a call moved the count inside.
    assert!(seen.len() > 9, "{} reports", seen.len());
}
