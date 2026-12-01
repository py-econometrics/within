//! The rigid coarse space of `S`: `e`'s levels and an anchor term's levels glued into rigid
//! components, each component's gauges one coarse column per channel. It holds `Z`, `SZ` and the
//! factor of the coarse matrix `S₀ = ZᵀSZ`, what a two-level map applies.

mod factor;
mod glue;
mod lift;
#[cfg(test)]
pub(crate) mod tests;

use rayon::prelude::*;
use schwarz_precond::{MemStack, StackReq};

use super::ReducedDesign;
use factor::CoarseFactor;
use glue::{GaugeBasis, Gauges};
use inflight::parallel::Threads;

/// Items per chunk of a placement by key, at least: the row grain the design's grouping used
/// before it moved to inflight's, where a gather's time was flat from 2^12 to 2^18 rows a task on
/// the 3-FE panel shuffled at 12 threads.
const ROW_GRAIN: usize = 1 << 14;

/// `out` holds `entry(i, item)` of each item, grouped by `key(item)` in input order, and
/// `offsets[k]` is where key `k`'s entries start, after `base`, one offset a key; in chunks of at
/// least `grain` items.
fn place_by_key<T: Sync, O: Send>(
    grain: usize,
    items: &[T],
    key: impl Fn(&T) -> usize + Sync,
    entry: impl Fn(usize, &T) -> O + Sync,
    out: &mut [O],
    offsets: &mut [usize],
    base: usize,
) {
    let places = Threads::All.places(items, grain, offsets.len(), |_, items, counts| {
        items.iter().for_each(|item| counts[key(item)] += 1);
    });
    for (o, p) in offsets.iter_mut().zip(places.offsets()) {
        *o = base + p;
    }
    places.place(items, out, |start, items, slots| {
        for (i, item) in (start..).zip(items) {
            slots.push(key(item), entry(i, item));
        }
    });
}

/// Nonzeros from which rayon beats one thread: the gather `Mᵀx` pays later than the row-blocked
/// `M c`. #607's values, unswept.
const PARALLEL_T_MUL: usize = 1 << 18;
const PARALLEL_MUL_ADD: usize = 1 << 16;

/// Rows of `M c` per parallel task, for `Z` and `SZ` alike. #607's value, unswept.
const MUL_ADD_BLOCK: usize = 4096;

/// Why `Coarse` keeps one-level Schwarz. The solve eliminates the term with the most coefficients
/// and glues its levels to an anchor term's through the rows they share; each rigid component of
/// levels gives one coarse direction per intercept and slope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoarseDecline {
    /// No other term has the eliminated term's intercept and slopes to anchor the rigid components.
    NoAnchorTerm,
    /// Too few levels share enough rows to glue: the rigid components would outnumber half the
    /// levels.
    NoRigidComponent,
    /// The eliminated term absorbs every coarse direction: none of its levels reaches two rigid
    /// components, or none leaves more than rounding.
    NoLiveColumn,
    /// The coarse matrix or its factor is too large for the observations: a loose bound on the
    /// matrix's blocks passes 2 values per observation, the factor would pass 1, or the factor's
    /// symbolic step fails.
    OverBudget,
    /// The coarse matrix's factor or its solve overflowed.
    NotFinite,
}

impl std::fmt::Display for CoarseDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoAnchorTerm => "no other term has the eliminated term's intercept and slopes",
            Self::NoRigidComponent => {
                "too few levels share enough rows to glue into rigid components"
            }
            Self::NoLiveColumn => "the eliminated term absorbs every coarse direction",
            Self::OverBudget => "the coarse matrix or its factor is too large for the observations",
            Self::NotFinite => "the coarse factor overflowed",
        })
    }
}

/// The coarse space `Z`, `SZ`, and the factor of `S₀ = ZᵀSZ`.
pub(crate) struct CoarseSpace {
    z: GaugeBasis,
    /// `SZ`, less `wide`'s correction where there are wide levels.
    sz: TwoWay,
    /// Wide levels' rows `s`: `S₀` is the factored block less `sᵀG⁻¹s`, bordered by them.
    wide: Option<WideCorrection>,
    factor: CoarseFactor,
}

impl CoarseSpace {
    /// The rigid coarse space over `design`'s unknowns, or why there is none.
    pub(crate) fn rigid(design: &ReducedDesign<'_>) -> Result<Self, CoarseDecline> {
        let gauges = Gauges::glue(design)?;
        lift::coarse_space(design, gauges)
    }

    /// Whether a kept term has `e`'s columns to anchor the gauges: [`rigid`](Self::rigid)'s first
    /// check, read from the layout alone.
    pub(crate) fn anchored(design: &ReducedDesign<'_>) -> bool {
        glue::Anchor::term(&design.split).is_some()
    }

    /// Number of coarse columns.
    pub(crate) fn n_columns(&self) -> usize {
        self.z.n_columns()
    }

    /// What [`solve`](Self::solve), [`sub_sz`](Self::sub_sz) and [`sz_t_mul`](Self::sz_t_mul)
    /// take from a stack.
    pub(crate) fn scratch(&self) -> StackReq {
        let wide = self.wide.as_ref().map_or(0, |w| w.rows.rank());
        self.factor.scratch().or(StackReq::new::<f64>(wide))
    }

    /// `out = Zᵀx`.
    pub(crate) fn z_t_mul(&self, x: &[f64], out: &mut [f64]) {
        self.z.t_mul(x, out);
    }

    /// `out += Z c`.
    pub(crate) fn add_z(&self, c: &[f64], out: &mut [f64]) {
        self.z.mul_add(c, out);
    }

    /// `v ← S₀⁻¹v`, a generalized inverse where `e` absorbs a combination of the gauges.
    pub(crate) fn solve(&self, v: &mut [f64], stack: &mut MemStack) {
        self.factor.solve(v, stack);
    }

    /// `out −= SZ c`.
    pub(crate) fn sub_sz(&self, c: &[f64], out: &mut [f64], stack: &mut MemStack) {
        self.sz.mul_add(c, -1.0, out);
        if let Some(wide) = &self.wide {
            wide.add(c, out, stack);
        }
    }

    /// `out = SZᵀ y`.
    pub(crate) fn sz_t_mul(&self, y: &[f64], out: &mut [f64], stack: &mut MemStack) {
        self.sz.t_mul(y, out);
        if let Some(wide) = &self.wide {
            wide.sub_transpose(y, out, stack);
        }
    }
}

/// Start offsets of `n_keys` runs of keys that arrive grouped, from the key of each item.
fn offsets(n_keys: usize, keys: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut offsets = vec![0usize; n_keys + 1];
    for k in keys {
        offsets[k + 1] += 1;
    }
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
    offsets
}

/// Sparse `n × m` held both ways, by column for `Mᵀx` and by nonempty row for `M c`: about 24 B a
/// nonzero against 12 for one layout, so that each product runs in parallel without a scatter.
/// Built by joining per-task pieces into one copy (the wiki's owner-computes, join over count-first:
/// the pieces' values are known only once the tasks ran); the join peaks at 32 B a nonzero, the
/// pieces' 16 beside the column view's 16.
struct TwoWay {
    col_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    col_val: Vec<f64>,
    rows: Vec<u32>,
    row_ptr: Vec<usize>,
    row_idx: Vec<u32>,
    row_val: Vec<f64>,
}

impl TwoWay {
    /// From `(column, row, value)` parts in column order, each dropped once read.
    fn from_parts(n: usize, m: usize, parts: Vec<Vec<(u32, u32, f64)>>) -> Self {
        let nnz = parts.iter().map(Vec::len).sum();
        let mut cols = Vec::with_capacity(nnz);
        let (mut col_idx, mut col_val) = (Vec::with_capacity(nnz), Vec::with_capacity(nnz));
        for part in parts {
            for (c, r, v) in part {
                cols.push(c);
                col_idx.push(r);
                col_val.push(v);
            }
        }
        let col_ptr = offsets(m, cols.iter().map(|&c| c as usize));
        // Each row view places an entry by its row, in column order: the same places twice.
        let (mut row_ptr, by_row) = (vec![0; n + 1], |&r: &u32| r as usize);
        let mut row_idx = vec![0u32; nnz];
        let column = |k, _: &u32| cols[k];
        place_by_key(
            ROW_GRAIN,
            &col_idx,
            by_row,
            column,
            &mut row_idx,
            &mut row_ptr[..n],
            0,
        );
        drop(cols);
        let mut row_val = vec![0.0; nnz];
        let value = |k, _: &u32| col_val[k];
        place_by_key(
            ROW_GRAIN,
            &col_idx,
            by_row,
            value,
            &mut row_val,
            &mut row_ptr[..n],
            0,
        );
        row_ptr[n] = nnz;
        let rows: Vec<u32> = (0..n as u32)
            .filter(|&r| row_ptr[r as usize + 1] > row_ptr[r as usize])
            .collect();
        let row_ptr = (rows.iter().map(|&r| row_ptr[r as usize]))
            .chain([nnz])
            .collect();
        Self {
            col_ptr,
            col_idx,
            col_val,
            rows,
            row_ptr,
            row_idx,
            row_val,
        }
    }

    fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// `out = Mᵀx`.
    fn t_mul(&self, x: &[f64], out: &mut [f64]) {
        let column = |(c, o): (usize, &mut f64)| {
            let span = self.col_ptr[c]..self.col_ptr[c + 1];
            *o = (self.col_idx[span.clone()].iter().zip(&self.col_val[span]))
                .map(|(&r, &v)| v * x[r as usize])
                .sum();
        };
        if self.nnz() >= PARALLEL_T_MUL {
            out.par_iter_mut().enumerate().for_each(column);
        } else {
            out.iter_mut().enumerate().for_each(column);
        }
    }

    /// `out += alpha M c`.
    fn mul_add(&self, c: &[f64], alpha: f64, out: &mut [f64]) {
        let row = |i: usize| -> f64 {
            let span = self.row_ptr[i]..self.row_ptr[i + 1];
            (self.row_idx[span.clone()].iter().zip(&self.row_val[span]))
                .map(|(&k, &v)| v * c[k as usize])
                .sum()
        };
        if self.nnz() < PARALLEL_MUL_ADD {
            for (i, &r) in self.rows.iter().enumerate() {
                out[r as usize] += alpha * row(i);
            }
            return;
        }
        out.par_chunks_mut(MUL_ADD_BLOCK)
            .enumerate()
            .for_each(|(j, block)| {
                let base = j * MUL_ADD_BLOCK;
                let lo = self.rows.partition_point(|&r| (r as usize) < base);
                let hi = (self.rows).partition_point(|&r| (r as usize) < base + block.len());
                for i in lo..hi {
                    block[self.rows[i] as usize - base] += alpha * row(i);
                }
            });
    }
}

/// The wide levels' rows `s = A_eᵀ A_k Z` and `F = A_kᵀ A_e` on them, so `SZ = SZ₀ − F G⁻¹ s`.
struct WideCorrection {
    rows: WideRows,
    f: TwoWay,
}

/// The wide levels' rows `s` over the live coarse columns, one per column of `e` with a nonzero
/// diagonal block `g`, with `g` and its inverse.
struct WideRows {
    ptr: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<f64>,
    /// Per row, `e`'s diagonal block entry `g` and `G_ee⁻¹`'s.
    gram: Vec<f64>,
    inverse: Vec<f64>,
    /// Per row, `e`'s level and column.
    at: Vec<(u32, u32)>,
}

impl WideRows {
    fn rank(&self) -> usize {
        self.gram.len()
    }

    /// `S₀`'s border `[s g]` past its `coarse` columns, as lower triplets.
    fn lower(&self, coarse: usize) -> impl Iterator<Item = (u32, u32, f64)> + '_ {
        (0..self.rank()).flat_map(move |h| {
            let row = (coarse + h) as u32;
            let span = self.ptr[h]..self.ptr[h + 1];
            let s = (self.cols[span.clone()].iter().zip(&self.vals[span]))
                .map(move |(&c, &v)| (c, row, v));
            std::iter::once((row, row, self.gram[h])).chain(s)
        })
    }

    /// Row `h` of `s c`.
    fn row_times(&self, h: usize, c: &[f64]) -> f64 {
        (self.ptr[h]..self.ptr[h + 1])
            .map(|k| self.vals[k] * c[self.cols[k] as usize])
            .sum()
    }
}

impl WideCorrection {
    /// `out += F G⁻¹ s c`.
    fn add(&self, c: &[f64], out: &mut [f64], stack: &mut MemStack) {
        let rows = &self.rows;
        let (solved, _) = stack.make_with(rows.rank(), |h| rows.row_times(h, c) * rows.inverse[h]);
        self.f.mul_add(&solved, 1.0, out);
    }

    /// `out −= (F G⁻¹ s)ᵀ y`.
    fn sub_transpose(&self, y: &[f64], out: &mut [f64], stack: &mut MemStack) {
        let rows = &self.rows;
        let (mut fy, _) = stack.make_with(rows.rank(), |_| 0.0);
        self.f.t_mul(y, &mut fy);
        for (h, f) in fy.iter().enumerate() {
            let q = f * rows.inverse[h];
            for k in rows.ptr[h]..rows.ptr[h + 1] {
                out[rows.cols[k] as usize] -= rows.vals[k] * q;
            }
        }
    }
}
