//! How right-hand sides split into blocks, and how many blocks run at once: decided here, once a call.
//!
//! | rows | widest block | at once |
//! |---|---|---|
//! | under 32,768 | a quarter of the columns, 1 to 8 | any number |
//! | under 262,144 | a quarter of the columns, 4 to 8 | any number |
//! | more | a quarter of the columns, 4 to 8 | four |
//! | more, with over twice as much memory for the unknowns | 8 | one |
//!
//! Wide blocks take fewer iterations on a hard problem, several at once keep the threads busy, and few
//! save memory. An `x` depends on the width of its block, so nothing here reads the number of threads.
//! The bounds are measured, on 5,000 to 1,000,000 rows and 4 threads.

use std::num::NonZeroUsize;

use inflight::pack::{Packing, DEFAULT_MAX_WIDTH};
use inflight::parallel::Threads;

use crate::Operator;

pub(super) const MANY_ROWS: usize = 262_144;
const FOUR: Threads = Threads::Count(NonZeroUsize::new(4).unwrap());

pub(super) struct Plan {
    pub(super) packing: Packing,
    pub(super) at_once: Threads,
}

impl Plan {
    pub(super) fn new(operator: &dyn Operator, columns: usize, local_size: Option<usize>) -> Self {
        let (rows, unknowns) = (operator.nrows(), operator.ncols());
        // A block's column holds a vector of the rows, and of the unknowns about seven and the window's.
        let window = local_size.unwrap_or(0).min(unknowns).saturating_mul(2);
        let of_unknowns = unknowns.saturating_mul(window.saturating_add(7));
        let quarter =
            |least| Packing::even().up_to(columns.div_ceil(4).clamp(least, DEFAULT_MAX_WIDTH));
        let (packing, at_once) = match rows {
            0..32_768 => (quarter(1), Threads::All),
            32_768..MANY_ROWS => (quarter(4), Threads::All),
            _ if of_unknowns <= rows.saturating_mul(2) => (quarter(4), FOUR),
            _ => (Packing::even(), Threads::ONE),
        };
        Self { packing, at_once }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::lsmr::fixtures::DenseOp;

    /// The widest block of 3, 16 and 40 columns, on both sides of each bound.
    #[rstest]
    #[case(32_767, 32_767, None, [1, 4, 8], Threads::All)]
    #[case(32_768, 32_768, None, [3, 4, 8], Threads::All)]
    #[case(262_143, 262_143, None, [3, 4, 8], Threads::All)]
    #[case(262_144, 74_898, None, [3, 4, 8], FOUR)]
    #[case(262_144, 74_899, None, [3, 8, 8], Threads::ONE)]
    #[case(262_144, 74_898, Some(1), [3, 8, 8], Threads::ONE)]
    #[case(262_144, 100, Some(usize::MAX), [3, 4, 8], FOUR)]
    fn the_size_sets_the_blocks(
        #[case] rows: usize,
        #[case] cols: usize,
        #[case] local_size: Option<usize>,
        #[case] widths: [usize; 3],
        #[case] at_once: Threads,
    ) {
        let data = vec![];
        let op = DenseOp { rows, cols, data };
        for (columns, width) in [3, 16, 40].into_iter().zip(widths) {
            let plan = Plan::new(&op, columns, local_size);
            assert_eq!(plan.packing.packs(columns).next().unwrap().0, width);
            assert_eq!(plan.at_once, at_once);
        }
    }
}
