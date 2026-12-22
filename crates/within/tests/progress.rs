//! What a Schwarz build counts: the vertices it factors, so its count moves inside one large block.

use std::sync::Mutex;

use inflight::{Control, Tally};
use within::{Solver, Step};

#[path = "common/orchestrate_helpers.rs"]
mod common;

#[test]
fn a_schwarz_rung_with_one_block_counts_inside_it() {
    let (workers, firms, years) = (4000, 3000, 8);
    // Two terms, so one block: the firms, every one of them observed.
    let categories = ndarray::Array2::from_shape_fn((workers * years, 2), |(row, term)| {
        let (worker, year) = (row / years, row % years);
        [worker, (worker * 7 + year * 13) % firms][term] as u32
    });
    let seen = Mutex::new(Vec::new());
    let tally = Tally::summing(|step| matches!(step, Step::Rung { .. }))
        .on_progress(|done, total| seen.lock().unwrap().push((done, total)));
    Solver::new_with(
        categories.view(),
        None,
        common::additive(),
        Control::listening(&tally),
    )
    .expect("setup");
    let seen = seen.into_inner().unwrap();
    let total = Some(firms as u64);
    assert!(seen.iter().all(|&(_, of)| of == total), "{seen:?}");
    assert!(seen.is_sorted(), "{seen:?}");
    assert_eq!(seen.last(), Some(&(firms as u64, total)));
    assert!(seen.len() > 3, "moved inside the block: {seen:?}");
}
