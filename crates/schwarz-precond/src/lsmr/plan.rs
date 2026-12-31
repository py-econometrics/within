//! How the right-hand sides of a call split into blocks, and how many of these run at once. Decided here
//! alone, once a call:
//!
//! | rows | widest block | at once |
//! |---|---|---|
//! | under 32,768 | a quarter of the columns, 1 to 8 | any number |
//! | under 262,144 | a quarter of the columns, 4 to 8 | any number |
//! | more | a quarter of the columns, 4 to 8 | four |
//! | more, and the unknowns' vectors hold over twice what the rows' do | 8 | one |
//!
//! - **Several at once** keep the threads busier than one does, whose every step ends in a wait.
//! - **Wide** blocks take fewer iterations on a hard problem.
//! - **Four or one at once** save memory. On fewer rows, one takes up to 1.6 times as long.
//!
//! An `x` depends on the width of its block, so nothing here reads the number of threads. The bounds rest
//! on timings and peaks of 5,000 to 1,000,000 rows on 4 threads.

use std::num::NonZeroUsize;

use inflight::pack::{Packing, DEFAULT_MAX_WIDTH};
use inflight::parallel::Threads;

pub(super) const MANY_ROWS: usize = 262_144;
const FOUR: Threads = Threads::Count(NonZeroUsize::new(4).unwrap());

pub(super) struct Plan {
    pub(super) packing: Packing,
    /// The blocks that run at once.
    pub(super) at_once: Threads,
}

impl Plan {
    /// For `columns` right-hand sides, reorthogonalized against `local_size` blocks.
    pub(super) fn new(rows: usize, unknowns: usize, columns: usize, local_size: usize) -> Self {
        // Beside one vector of the rows, a column of a block holds six of the unknowns, the window's and
        // scratch; without a window, peaks fit seven.
        let of_unknowns = local_size.saturating_mul(2).saturating_add(7);
        let mostly_unknowns = unknowns.saturating_mul(of_unknowns) > 2 * rows;
        let quarter = |least| {
            let widest = columns.div_ceil(4).clamp(least, DEFAULT_MAX_WIDTH);
            Packing::even().up_to(widest)
        };
        let (packing, at_once) = match rows {
            0..32_768 => (quarter(1), Threads::All),
            32_768..MANY_ROWS => (quarter(4), Threads::All),
            _ if !mostly_unknowns => (quarter(4), FOUR),
            _ => (Packing::even(), Threads::ONE),
        };
        Self { packing, at_once }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    /// The widest block of 1, 3, 8, 16 and 40 columns, on both sides of each bound.
    #[rstest]
    #[case::few_rows(32_767, 32_767, 0, [1, 1, 2, 4, 8], Threads::All)]
    #[case::more(32_768, 32_768, 0, [1, 3, 4, 4, 8], Threads::All)]
    #[case::many_unknowns(262_143, 262_143, 0, [1, 3, 4, 4, 8], Threads::All)]
    #[case::many_rows(262_144, 74_898, 0, [1, 3, 4, 4, 8], FOUR)]
    #[case::many_of_both(262_144, 74_899, 0, [1, 3, 8, 8, 8], Threads::ONE)]
    #[case::a_window(262_144, 74_898, 1, [1, 3, 8, 8, 8], Threads::ONE)]
    fn the_shape_sets_the_blocks(
        #[case] rows: usize,
        #[case] unknowns: usize,
        #[case] local_size: usize,
        #[case] widths: [usize; 5],
        #[case] at_once: Threads,
    ) {
        for (columns, width) in [1, 3, 8, 16, 40].into_iter().zip(widths) {
            let plan = Plan::new(rows, unknowns, columns, local_size);
            assert_eq!(plan.packing.packs(columns).next().unwrap().0, width);
            assert_eq!(plan.at_once, at_once);
        }
    }
}
