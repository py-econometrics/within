//! How the right-hand sides of a call split into blocks, and whether these run side by side. This is
//! decided here alone, once a call:
//!
//! | rows | blocks | run |
//! |---|---|---|
//! | under 32,768 | as wide as four need to hold all columns | side by side |
//! | from there | the same, but at least 4 wide where there are columns enough | side by side |
//! | from 262,144, and over one unknown per 4 rows | 8 wide | one after another |
//!
//! - **Four side by side** keep the threads busier than one does, whose every step ends in a wait.
//! - **Wider** ones take fewer iterations on a hard problem.
//! - **One after another** saves memory: per column a block holds about one vector of the rows and seven
//!   of the unknowns. On fewer rows it saves less than the time it costs, up to 1.6 times as much.
//!
//! It goes by the shape alone, as an `x` depends on its block and must not on the number of threads.
//! The bounds rest on timings and peaks of 5,000 to 1,000,000 rows, on 4 threads.

use inflight::pack::{Packing, DEFAULT_MAX_WIDTH};
use inflight::parallel::Threads;

/// Blocks to split into, where their least and largest widths allow it.
const BLOCKS: usize = 4;
/// Rows from which a block has at least [`WIDE`] columns.
const WIDE_ROWS: usize = 32_768;
const WIDE: usize = 4;
/// Rows from which the memory of blocks side by side matters more than their time.
pub(super) const MANY_ROWS: usize = 262_144;
/// Rows per unknown below which the unknowns take most of that memory.
const ROWS_PER_UNKNOWN: usize = 4;

/// See the [module](self).
pub(super) struct Plan {
    /// The columns of each block.
    pub(super) packing: Packing,
    /// The threads that take a block each.
    pub(super) blocks: Threads,
}

impl Plan {
    pub(super) fn new(rows: usize, unknowns: usize, columns: usize) -> Self {
        if rows >= MANY_ROWS && unknowns > rows / ROWS_PER_UNKNOWN {
            return Self {
                packing: Packing::even(),
                blocks: Threads::ONE,
            };
        }
        let least = if rows < WIDE_ROWS { 1 } else { WIDE };
        let width = columns.div_ceil(BLOCKS).clamp(least, DEFAULT_MAX_WIDTH);
        Self {
            packing: Packing::even().up_to(width),
            blocks: Threads::All,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    /// The widest block of 1, 3, 8, 16 and 32 columns, on both sides of each bound.
    #[rstest]
    #[case::few_rows(32_767, 32_767, [1, 1, 2, 4, 8], true)]
    #[case::more(32_768, 32_768, [1, 3, 4, 4, 8], true)]
    #[case::many_unknowns(262_143, 262_143, [1, 3, 4, 4, 8], true)]
    #[case::many_rows(262_144, 65_536, [1, 3, 4, 4, 8], true)]
    #[case::many_of_both(262_144, 65_537, [1, 3, 8, 8, 8], false)]
    fn the_shape_sets_the_blocks(
        #[case] rows: usize,
        #[case] unknowns: usize,
        #[case] widths: [usize; 5],
        #[case] side_by_side: bool,
    ) {
        for (columns, width) in [1, 3, 8, 16, 32].into_iter().zip(widths) {
            let Plan { packing, blocks } = Plan::new(rows, unknowns, columns);
            assert_eq!(packing.packs(columns).next().unwrap().0, width, "{columns}");
            assert_eq!(blocks == Threads::All, side_by_side);
        }
    }
}
