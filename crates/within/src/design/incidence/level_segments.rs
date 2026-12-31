//! Each level's positions as one segment, and the segmented passes over them.

use std::mem;
use std::ops::Range;
use std::slice;

use inflight::pack::{with_width, DEFAULT_MAX_WIDTH};
use inflight::parallel::{Accumulators, Blocks, Chunks, Pieces, Split, Threads};
use schwarz_precond::{MemStack, PackMut, StackReq};

use super::row_index::fold_rows;
use super::RowIndex;
use crate::PAR_THRESHOLD;

/// Rows of whole segments per task, at least, and per piece of a long level, about; on a short panel
/// fewer, see [`LevelSegments::new`].
const TASK_ROWS: usize = 16_384;
/// Rows past which a level is long: a fitted pass, or [`LevelSegments::levels`], runs it in
/// pieces, not as one task.
const LONG_ROWS: usize = 4 * TASK_ROWS;
/// Rows per leaf of one level's fold; above `PAR_THRESHOLD`, so a sequential fold never joins.
pub(crate) const LEVEL_LEAF: usize = PAR_THRESHOLD.next_power_of_two();

/// Level `l` owns the positions `offsets[l]..offsets[l + 1]`: rows, for rows sorted by level, or
/// positions of a [`RowIndex`]. Its passes cut the segments into tasks of whole segments, the long
/// levels of a fitted pass and of [`levels`](Self::levels) into pieces, and a sum's tasks into
/// leaves, by the offsets and the sum's length alone: every pass is independent of the thread
/// count.
#[derive(Clone, Debug)]
pub(crate) struct LevelSegments {
    offsets: Vec<usize>,
    /// The tasks: whole levels, a long level alone.
    tasks: Cuts,
    /// The runs of a fitted pass and of [`levels`](Self::levels): the tasks, with each long
    /// level's cut into pieces.
    runs: Cuts,
}

/// `K` columns of row-major blocks [`width`](Self::width) columns wide, from
/// [`first`](Self::first).
pub(crate) trait Columns<const K: usize>: Copy {
    fn width(self) -> usize;
    fn first(self) -> usize;

    /// These columns of row `i` of `block`.
    #[inline(always)]
    fn row(self, block: &[f64], i: usize) -> &[f64; K] {
        let at = i * self.width() + self.first();
        block[at..at + K].first_chunk().unwrap()
    }

    /// These columns of row `i` of `block`, written.
    #[inline(always)]
    fn row_mut(self, block: &mut [f64], i: usize) -> &mut [f64; K] {
        let at = i * self.width() + self.first();
        block[at..at + K].first_chunk_mut().unwrap()
    }

    /// These columns of each row of `block`.
    #[inline(always)]
    fn rows(self, block: &[f64]) -> impl Iterator<Item = &[f64; K]> {
        let rows = block.chunks_exact(self.width());
        rows.map(move |row| row[self.first()..].first_chunk().unwrap())
    }

    /// These columns of each row of `block`, written.
    #[inline(always)]
    fn rows_mut(self, block: &mut [f64]) -> impl Iterator<Item = &mut [f64; K]> {
        let rows = block.chunks_exact_mut(self.width());
        rows.map(move |row| row[self.first()..].first_chunk_mut().unwrap())
    }

    /// Where a block holds `rows`.
    #[inline(always)]
    fn values(self, rows: &Range<usize>) -> Range<usize> {
        rows.start * self.width()..rows.end * self.width()
    }

    /// The `c`th of these columns.
    #[inline(always)]
    fn column(self, c: usize) -> Group<1> {
        Group {
            width: self.width(),
            first: self.first() + c,
        }
    }
}

/// All `K` columns of blocks that wide: a type, so its stride folds wherever it is passed.
#[derive(Clone, Copy)]
pub(crate) struct Whole<const K: usize>;

impl<const K: usize> Columns<K> for Whole<K> {
    #[inline(always)]
    fn width(self) -> usize {
        K
    }

    #[inline(always)]
    fn first(self) -> usize {
        0
    }

    // The block as its rows: one bounds check each, not the two of a range. One column indexes its
    // values: unoptimised, `as_chunks` makes several calls per row.

    #[inline(always)]
    fn row(self, block: &[f64], i: usize) -> &[f64; K] {
        if K == 1 {
            return slice::from_ref(&block[i]).first_chunk().unwrap();
        }
        &block.as_chunks().0[i]
    }

    #[inline(always)]
    fn row_mut(self, block: &mut [f64], i: usize) -> &mut [f64; K] {
        if K == 1 {
            return slice::from_mut(&mut block[i]).first_chunk_mut().unwrap();
        }
        &mut block.as_chunks_mut().0[i]
    }

    #[inline(always)]
    fn rows(self, block: &[f64]) -> impl Iterator<Item = &[f64; K]> {
        block.as_chunks().0.iter()
    }

    #[inline(always)]
    fn rows_mut(self, block: &mut [f64]) -> impl Iterator<Item = &mut [f64; K]> {
        block.as_chunks_mut().0.iter_mut()
    }
}

/// Columns `first..first + K` of blocks `width` wide.
#[derive(Clone, Copy)]
pub(crate) struct Group<const K: usize> {
    width: usize,
    first: usize,
}

impl<const K: usize> Columns<K> for Group<K> {
    #[inline(always)]
    fn width(self) -> usize {
        self.width
    }

    #[inline(always)]
    fn first(self) -> usize {
        self.first
    }
}

/// Runs `$body` with `$at` as [`Columns`] of a kernel's width: the block whole where it is one, else
/// group by group over `$columns`.
macro_rules! for_columns {
    ($SEVERAL:ident, $columns:expr, $at:ident => $body:expr) => {
        match $columns {
            1 => {
                let $at = Whole::<1>;
                $body
            }
            width @ ..=DEFAULT_MAX_WIDTH if const { $SEVERAL } => with_width!(width, K => {
                let $at = Whole::<K>;
                $body
            }),
            width if const { $SEVERAL } => {
                for first in (0..width).step_by(DEFAULT_MAX_WIDTH) {
                    with_width!(DEFAULT_MAX_WIDTH.min(width - first), K => {
                        let $at = Group::<K> { width, first };
                        $body
                    })
                }
            }
            width => unreachable!("{width} columns of a pass on one"),
        }
    };
}

/// A map of each row by itself, on a run of rows.
pub(crate) type RowMap<'a> = &'a (dyn Fn(PackMut) + Sync);

/// A map that fits each level from its segment's moments: [`moments`](Self::moments) over runs of a
/// level's rows add up to the level's, [`fit`](Self::fit) turns them into its fit, and
/// [`apply`](Self::apply) runs on runs of its rows with it. Each is on columns `at` of its blocks,
/// and gives a column the bits it has alone.
pub(crate) trait FittedMap: Sync {
    /// `m`, the moments of a level's rows from `start`, `segment` their values.
    fn moments<const K: usize>(
        &self,
        at: impl Columns<K>,
        start: usize,
        segment: &mut [f64],
        m: &mut [f64],
    );
    /// Level `level`'s moments `m` into its fit; `segment` is all its rows.
    fn fit<const K: usize>(
        &self,
        at: impl Columns<K>,
        level: usize,
        segment: &[f64],
        m: &mut [f64],
    );
    /// A level's rows from `start`, `segment` their values, with its `fit`.
    fn apply<const K: usize>(
        &self,
        at: impl Columns<K>,
        start: usize,
        segment: &mut [f64],
        fit: &[f64],
    );
}

/// A sum that fits each level from its moments, as [`FittedMap`]: `apply` adds into `acc`.
pub(crate) trait FittedSum: Sync {
    /// `m`, the moments of rows `rows` of a level.
    fn moments<const K: usize>(&self, at: impl Columns<K>, rows: Range<usize>, m: &mut [f64]);
    /// Level `level`'s moments `m` into its fit.
    fn fit<const K: usize>(&self, at: impl Columns<K>, level: usize, m: &mut [f64]);
    /// Rows `rows` of a level into `acc`, with its `fit`.
    fn apply<const K: usize>(
        &self,
        at: impl Columns<K>,
        rows: Range<usize>,
        fit: &[f64],
        acc: &mut [f64],
    );
}

/// Runs of positions: run `k` from position `rows[k]`, in level `levels[k]`, to the next run's
/// start.
#[derive(Clone, Debug, Default)]
struct Cuts {
    levels: Vec<usize>,
    rows: Vec<usize>,
}

impl Cuts {
    fn push(&mut self, level: usize, row: usize) {
        self.levels.push(level);
        self.rows.push(row);
    }

    /// Number of runs.
    fn len(&self) -> usize {
        self.levels.len() - 1
    }

    /// How many runs a leaf of a sum of length `n` takes: four, and more for a long sum, so that the
    /// leaf has four rows for each entry of its accumulator. Where even four leaves have fewer, there
    /// are four: more would mostly clear and add up accumulators.
    fn per_leaf(&self, n: usize) -> usize {
        let leaves = (self.rows[self.len()] / (4 * n).max(1)).max(4);
        self.len().div_ceil(leaves).max(4)
    }

    /// The leaves of a sum of length `n`.
    fn n_leaves(&self, n: usize) -> usize {
        self.len().div_ceil(self.per_leaf(n))
    }
}

impl LevelSegments {
    /// The segments of `levels` if they are non-decreasing, else `None`.
    pub(super) fn of(levels: &[u32], n_levels: usize) -> Option<Self> {
        let mut offsets = vec![0; n_levels + 1];
        let mut previous = None;
        // One store per segment: a per-row increment chains each through one counter.
        for segment in levels.chunk_by(|a, b| a == b) {
            if previous > Some(segment[0]) {
                return None;
            }
            previous = Some(segment[0]);
            offsets[segment[0] as usize + 1] = segment.len();
        }
        for level in 0..n_levels {
            offsets[level + 1] += offsets[level];
        }
        Some(Self::new(offsets))
    }

    /// Segments whose level `l` owns rows `offsets[l]..offsets[l + 1]`, in tasks of whole levels, a
    /// long level alone.
    pub(super) fn new(offsets: Vec<usize>) -> Self {
        let n_levels = offsets.len() - 1;
        // 32 tasks let a few threads share evenly; under 2,048 rows a task's dispatch shows.
        let task_rows = offsets[n_levels].div_ceil(32).clamp(2_048, TASK_ROWS);
        let (mut tasks, mut start) = (Cuts::default(), 0);
        tasks.push(0, offsets[0]);
        for level in 0..n_levels {
            let (first, end) = (offsets[level], offsets[level + 1]);
            if end - first > LONG_ROWS && first > start {
                tasks.push(level, first);
                start = first;
            }
            if end - start >= task_rows || level + 1 == n_levels {
                tasks.push(level + 1, end);
                start = end;
            }
        }
        let mut runs = Cuts::default();
        runs.push(tasks.levels[0], tasks.rows[0]);
        for k in 0..tasks.len() {
            let (level, first, next) = (tasks.levels[k], tasks.rows[k], tasks.rows[k + 1]);
            if offsets[level + 1] - offsets[level] > LONG_ROWS {
                let pieces = (next - first).div_ceil(task_rows);
                for piece in 1..pieces {
                    runs.push(level, first + piece * (next - first) / pieces);
                }
            }
            runs.push(tasks.levels[k + 1], next);
        }
        Self {
            offsets,
            tasks,
            runs,
        }
    }

    pub(crate) fn n_levels(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The level of each position, `l` across level `l`'s segment: the levels of rows sorted by
    /// level, read off the offsets instead of gathered. A run at a time, so a long level fills in
    /// pieces.
    pub(super) fn levels(&self) -> Vec<u32> {
        let mut out = vec![0; self.n_rows()];
        let runs = Pieces::new(&mut out[..], &self.runs.rows);
        Threads::All.for_each_item(runs, |run, mut values| {
            let (mut level, mut at) = (self.runs.levels[run], self.runs.rows[run]);
            assert!(
                self.offsets[level] <= at,
                "a run starts inside its first level"
            );
            while !values.is_empty() {
                // The segment's end, or the run's in a long level's piece.
                let end = self.offsets[level + 1].min(at + values.len());
                let (segment, tail) = mem::take(&mut values).split_at_mut(end - at);
                segment.fill(level as u32);
                (values, at, level) = (tail, end, level + 1);
            }
        });
        out
    }

    /// Level `level`'s segment.
    pub(crate) fn rows(&self, level: usize) -> Range<usize> {
        self.offsets[level]..self.offsets[level + 1]
    }

    fn n_rows(&self) -> usize {
        self.offsets[self.n_levels()]
    }

    fn n_tasks(&self) -> usize {
        self.tasks.len()
    }

    fn n_runs(&self) -> usize {
        self.runs.len()
    }

    /// Whether level `level` runs in pieces in a fitted pass and in [`levels`](Self::levels).
    fn long(&self, level: usize) -> bool {
        self.rows(level).len() > LONG_ROWS
    }

    /// Run `run`'s rows.
    fn run_rows(&self, run: usize) -> Range<usize> {
        self.runs.rows[run]..self.runs.rows[run + 1]
    }

    /// `v` as one item per level, its rows, for [`for_each_level`](Self::for_each_level).
    pub(crate) fn by_level<'a>(&'a self, v: &'a mut [f64]) -> Pieces<'a, &'a mut [f64]> {
        Pieces::new(v, &self.offsets)
    }

    /// `f(level, rows, part)` for each level, `part` its item of `parts`; tasks run concurrently.
    pub(crate) fn for_each_level<P: Split>(
        &self,
        parts: P,
        f: impl Fn(usize, Range<usize>, P::Item) + Sync,
    ) {
        assert_eq!(parts.n_items(), self.n_levels(), "one item per level");
        let levels = Pieces::new(0..self.n_levels(), &self.tasks.levels);
        let parts = Pieces::new(parts, &self.tasks.levels);
        Threads::All.for_each_item((levels, parts), |_, (levels, mut parts)| {
            for level in levels {
                let (part, rest) = parts.split_at(1);
                f(level, self.rows(level), part.into_item());
                parts = rest;
            }
        });
    }

    /// Each level's fold of its rows: `step(state, level, row)` from `init` over leaves of
    /// [`LEVEL_LEAF`] positions, `merge`d in a fixed binary tree, into `out[level]`; `rows` maps
    /// positions to rows, `None` for rows sorted by level.
    pub(super) fn fold<S: Copy + Send + Sync>(
        &self,
        rows: Option<&RowIndex>,
        init: S,
        step: &(impl Fn(&mut S, usize, usize) + Sync),
        merge: &(impl Fn(&mut S, &S) + Sync),
        out: &mut [S],
    ) {
        let level_fold = |level: usize, at: Range<usize>| {
            let leaf = |at: Range<usize>| match rows {
                None => fold_rows(at, level, init, step),
                Some(rows) => rows.fold(at, level, init, step),
            };
            let merge = |mut left: S, right: S| {
                merge(&mut left, &right);
                left
            };
            Threads::All.fold_tree(Blocks::new(at, LEVEL_LEAF), |(_, at)| leaf(at), merge)
        };
        self.for_each_level(out, |level, at, slot| *slot = level_fold(level, at));
    }

    /// Each long level's fit, in each of its pieces' `len` values of `fits`, each piece's moments
    /// before: the pieces' moments summed in order, then `fit(level, moments)`.
    fn join_pieces(&self, fits: &mut [f64], len: usize, mut fit: impl FnMut(usize, &mut [f64])) {
        let mut start = 0;
        for group in self.runs.levels[..self.n_runs()].chunk_by(|a, b| a == b) {
            let pieces = start * len..(start + group.len()) * len;
            start += group.len();
            if !self.long(group[0]) {
                continue;
            }
            let (head, rest) = fits[pieces].split_at_mut(len);
            for piece in rest.chunks_exact(len) {
                head.iter_mut().zip(piece).for_each(|(h, p)| *h += p);
            }
            fit(group[0], head);
            for piece in rest.chunks_exact_mut(len) {
                piece.copy_from_slice(head);
            }
        }
    }

    /// `pass` on each level's segment of `f(v)`, its moments `len` rows; each level's fit into `fits`,
    /// level-major, if given. `f` runs once on each run of rows, before `pass` does. A long level's
    /// rows run in pieces at once, its moments before its fit before its applies.
    pub(crate) fn map_fitted<const SEVERAL: bool>(
        &self,
        v: PackMut,
        len: usize,
        stack: &mut MemStack,
        f: RowMap,
        pass: &impl FittedMap,
        mut fits: Option<&mut [f64]>,
    ) {
        let (columns, v) = (v.width(), v.into_flat());
        let len = len * columns;
        let (mut scratch, _) = stack.make_with(self.n_runs() * len, |_| 0.0);
        if self.runs.len() > self.tasks.len() {
            let parts = (
                Pieces::new(Chunks::equal(&mut *v, self.n_rows()), &self.runs.rows),
                Chunks::equal(&mut scratch, self.n_runs()),
            );
            Threads::All.for_each_item(parts, |run, (segment, m)| {
                let (level, row) = (self.runs.levels[run], self.runs.rows[run]);
                if self.long(level) {
                    let segment = segment.into_values();
                    f(PackMut::new(segment, columns));
                    for_columns!(SEVERAL, columns, at => pass.moments(at, row, segment, m));
                }
            });
            self.join_pieces(&mut scratch, len, |level, m| {
                let rows = self.rows(level);
                for_columns!(SEVERAL, columns, at => {
                    pass.fit(at, level, &v[at.values(&rows)], m)
                });
                if let Some(fits) = fits.as_deref_mut() {
                    fits[level * len..(level + 1) * len].copy_from_slice(m);
                }
            });
        }
        // A short level fits into its own slot of `fits` if given, else into its run's scratch.
        let outs = fits.unwrap_or_default();
        let parts = (
            Pieces::new(Chunks::equal(v, self.n_rows()), &self.runs.rows),
            Chunks::equal(&mut scratch, self.n_runs()),
            Pieces::new(Chunks::equal(outs, self.n_levels()), &self.runs.levels),
        );
        Threads::All.for_each_item(parts, |run, (rows, m, outs)| {
            let (first, row) = (self.runs.levels[run], self.runs.rows[run]);
            let (rows, outs) = (rows.into_values(), outs.into_values());
            if !self.long(first) {
                f(PackMut::new(rows, columns));
            }
            for_columns!(SEVERAL, columns, at => {
                if self.long(first) {
                    pass.apply(at, row, rows, m);
                } else {
                    let (mut rows, mut outs) = (&mut *rows, outs.chunks_exact_mut(len));
                    for level in first..self.runs.levels[run + 1] {
                        let (start, n) = (self.offsets[level], self.rows(level).len());
                        let (segment, tail) = mem::take(&mut rows).split_at_mut(n * columns);
                        let m = outs.next().unwrap_or(&mut *m);
                        pass.moments(at, start, segment, m);
                        pass.fit(at, level, segment, m);
                        pass.apply(at, start, segment, m);
                        rows = tail;
                    }
                }
            });
        });
    }

    /// `out = Σ_l` `pass` on each level, its applies into their leaf's zeroed `acc`; long levels
    /// as in [`map_fitted`](Self::map_fitted), the leaves added up as in [`sum`](Self::sum).
    pub(crate) fn sum_fitted<const SEVERAL: bool>(
        &self,
        out: PackMut,
        len: usize,
        stack: &mut MemStack,
        pass: &impl FittedSum,
    ) {
        // The leaves of one column, so each column's sum is its own at any count.
        let (columns, per_leaf) = (out.width(), self.runs.per_leaf(out.rows()));
        let out = out.into_flat();
        let n = out.len();
        let len = len * columns;
        let n_leaves = self.runs.len().div_ceil(per_leaf);
        let (mut rest, stack) = stack.make_with((n_leaves - 1) * n, |_| 0.0);
        let (mut fits, _) = stack.make_with(self.n_runs() * len, |_| 0.0);
        if self.runs.len() > self.tasks.len() {
            let moments = Chunks::equal(&mut fits, self.n_runs());
            Threads::All.for_each_item(moments, |run, m| {
                let level = self.runs.levels[run];
                if self.long(level) {
                    for_columns!(SEVERAL, columns, at => pass.moments(at, self.run_rows(run), m));
                }
            });
            self.join_pieces(&mut fits, len, |level, m| {
                for_columns!(SEVERAL, columns, at => pass.fit(at, level, m));
            });
        }
        let leaves = (
            Blocks::new(Chunks::equal(&mut fits, self.n_runs()), per_leaf),
            Accumulators::new(out, &mut rest, n_leaves),
        );
        Threads::All.fold_tree(
            leaves,
            |((start, fits), first)| {
                first.fill(0.0);
                let runs = start..start + fits.n_items();
                for (run, m) in runs.zip(fits.into_values().chunks_exact_mut(len)) {
                    let levels = self.runs.levels[run]..self.runs.levels[run + 1];
                    let long = self.long(levels.start);
                    for_columns!(SEVERAL, columns, at => {
                        if long {
                            pass.apply(at, self.run_rows(run), m, first);
                        } else {
                            for level in levels.clone() {
                                let rows = self.rows(level);
                                pass.moments(at, rows.clone(), m);
                                pass.fit(at, level, m);
                                pass.apply(at, rows, m, first);
                            }
                        }
                    });
                }
                first
            },
            |left, right| {
                for (a, b) in left.iter_mut().zip(&*right) {
                    *a += b;
                }
                left
            },
        );
    }

    /// `out = Σ_l f_l`, `f(level, rows, acc, scratch)` adding level `level`'s part into its leaf's
    /// zeroed `acc`, with `len` values of scratch per leaf. The leaves add up in a tree fixed by
    /// their count; the leftmost leaf's `acc` is `out` itself.
    pub(crate) fn sum(
        &self,
        out: &mut [f64],
        len: usize,
        stack: &mut MemStack,
        f: &(impl Fn(usize, Range<usize>, &mut [f64], &mut [f64]) + Sync),
    ) {
        let (n, per_leaf) = (out.len(), self.tasks.per_leaf(out.len()));
        let n_leaves = self.n_leaves(n);
        let (mut rest, stack) = stack.make_with((n_leaves - 1) * n, |_| 0.0);
        let (mut scratch, _) = stack.make_with(n_leaves * len, |_| 0.0);
        let leaves = (
            Blocks::new(0..self.n_tasks(), per_leaf),
            Accumulators::new(out, &mut rest, n_leaves),
            Chunks::equal(&mut scratch, n_leaves),
        );
        Threads::All.fold_tree(
            leaves,
            |((_, tasks), first, scratch)| {
                first.fill(0.0);
                for level in self.tasks.levels[tasks.start]..self.tasks.levels[tasks.end] {
                    f(level, self.rows(level), first, scratch);
                }
                first
            },
            |left, right| {
                for (a, b) in left.iter_mut().zip(&*right) {
                    *a += b;
                }
                left
            },
        );
    }

    /// What a fitted pass takes from a stack for a sum of length `n` and `len` moments per run,
    /// each on `columns` columns.
    pub(crate) fn scratch(&self, n: usize, len: usize, columns: usize) -> StackReq {
        // A fitted sum's leaf accumulators, then either pass's moments.
        let rest = (self.runs.n_leaves(n) - 1) * n;
        StackReq::new::<f64>((rest + self.n_runs() * len).saturating_mul(columns))
    }

    /// [`sum`](Self::sum)'s leaves for a sum of length `n`.
    pub(crate) fn n_leaves(&self, n: usize) -> usize {
        self.tasks.n_leaves(n)
    }

    /// What [`sum`](Self::sum) takes from a stack for a sum of length `n` and `len` values of
    /// scratch per leaf.
    pub(crate) fn sum_scratch(&self, n: usize, len: usize) -> StackReq {
        let n_leaves = self.n_leaves(n);
        StackReq::new::<f64>((n_leaves - 1) * n).and(StackReq::new::<f64>(n_leaves * len))
    }
}

#[cfg(test)]
mod tests {
    use inflight::parallel::testing::assert_pool_independent;

    use super::{LevelSegments, LONG_ROWS, TASK_ROWS};

    #[test]
    fn sorted_levels_count_their_segments_and_a_descent_has_none() {
        let segments = LevelSegments::of(&[0, 0, 1, 3, 3], 4).unwrap();
        assert_eq!(segments.offsets, [0, 2, 3, 3, 5]);
        assert!(LevelSegments::of(&[1, 1, 0], 2).is_none());
    }

    /// The levels read off the offsets are the sorted levels on any pool: a long level filled in
    /// pieces, short and empty levels around it.
    #[test]
    fn levels_from_the_offsets_are_the_sorted_levels_on_any_pool() {
        let sizes = [(0, 3), (2, LONG_ROWS + 1), (3, 1), (5, TASK_ROWS + 1)];
        let sorted: Vec<u32> = (sizes.iter())
            .flat_map(|&(level, rows)| std::iter::repeat_n(level, rows))
            .collect();
        let segments = LevelSegments::of(&sorted, 7).unwrap();
        assert!(segments.long(2) && segments.n_runs() > segments.n_tasks());
        assert_eq!(assert_pool_independent(|| segments.levels()), sorted);
    }

    /// A long level is a task alone, and the runs cut it into pieces.
    #[test]
    fn a_long_level_is_a_task_alone_in_pieces() {
        let segments = LevelSegments::new(vec![0, 10, 70_010, 70_015]);
        assert_eq!(segments.tasks.rows, [0, 10, 70_010, 70_015]);
        // Of 2,188 rows or less, a 32nd of the panel.
        let pieces = (0..=32).map(|piece| 10 + piece * 70_000 / 32);
        let runs = [0].into_iter().chain(pieces).chain([70_015]);
        assert_eq!(segments.runs.rows, Vec::from_iter(runs));
    }

    /// A few threads share the tasks and the leaves of a short panel evenly.
    #[test]
    fn a_short_panel_has_tasks_and_leaves_enough() {
        let cuts = |rows: usize| {
            let segments = LevelSegments::new((0..=rows).step_by(10).collect());
            (segments.n_tasks(), segments.n_leaves(rows / 100))
        };
        assert_eq!(cuts(1_000), (1, 1));
        assert_eq!(cuts(100_010), (32, 8));
        assert_eq!(cuts(1_000_000), (62, 16));
    }

    /// A sum as long as the panel has four leaves on few rows and on many.
    #[test]
    fn a_long_sum_has_four_leaves() {
        for rows in [100_010, 300_000, 1_000_000, 10_000_000] {
            let segments = LevelSegments::new((0..=rows).step_by(10).collect());
            assert_eq!(segments.n_leaves(rows), 4);
        }
    }
}
