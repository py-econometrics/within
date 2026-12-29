//! Kernels on `K` columns stored row by row: elementwise updates, and products summed in a tree
//! fixed by the row count, so that no bit depends on the threads.

#[cfg(test)]
mod tests;

use inflight::parallel::{Blocks, Chunks, Split, Threads};
use inflight::Interruption;

use crate::PackMut;

/// The entries of a `K × K` matrix, `[i][j]`.
pub(super) type Square<const K: usize> = [[f64; K]; K];

/// Entries a thread takes at a time: enough to clear rayon's dispatch, few enough to stay in L1.
const CHUNK: usize = 4096;
/// Below this many entries an elementwise kernel runs on the calling thread: rayon's wake and steal
/// would dominate.
const PAR_ENTRIES: usize = 10_000;
/// Below this many a sum does, whose tree forks more often.
const SUM_PAR_ENTRIES: usize = 1 << 16;

/// Asked before each chunk of a long pass over the rows, which its first error ends.
pub(super) type Check<'a> = &'a (dyn Fn() -> Result<(), Interruption> + Sync);

fn threads(entries: usize, least: usize) -> Threads {
    match entries >= least {
        true => Threads::All,
        false => Threads::ONE,
    }
}

/// `f(rows)` over the rows of `input`, which hold `K` entries each.
pub(super) fn each<const K: usize, P: Split>(input: P, f: impl Fn(P) + Sync) {
    let threads = threads(input.n_items() * K, PAR_ENTRIES);
    threads.for_each_chunk(input, CHUNK / K, |_, rows| f(rows));
}

/// `f(start, rows)`, as [`each`], under `check`.
fn try_each<const K: usize, P: Split>(
    input: P,
    check: Check,
    f: impl Fn(usize, P) + Sync,
) -> Result<(), Interruption> {
    let threads = threads(input.n_items() * K, PAR_ENTRIES);
    threads.try_for_each_item(Blocks::new(input, CHUNK / K), |_, (start, rows)| {
        check()?;
        f(start, rows);
        Ok(())
    })
}

/// `x ← f(x, y)`, row by row.
pub(super) fn zip_rows<const K: usize>(
    x: &mut [[f64; K]],
    y: &[[f64; K]],
    f: impl Fn(&[f64; K], &[f64; K]) -> [f64; K] + Sync,
) {
    debug_assert_eq!(x.len(), y.len());
    each::<K, _>((x, y), |(x, y): (&mut [[f64; K]], &[[f64; K]])| {
        x.iter_mut().zip(y).for_each(|(x, y)| *x = f(x, y));
    });
}

/// `x ← [columns]`, zero for a column there is none of.
pub(super) fn interleave<const K: usize>(
    x: &mut [[f64; K]],
    columns: [Option<&[f64]>; K],
    check: Check,
) -> Result<(), Interruption> {
    try_each::<K, _>(x, check, |start, rows: &mut [[f64; K]]| {
        for (i, x) in rows.iter_mut().enumerate() {
            *x = columns.map(|column| column.map_or(0.0, |column| column[start + i]));
        }
    })
}

/// `x · m`.
#[inline(always)]
pub(super) fn row_mul<const K: usize>(x: &[f64; K], m: &Square<K>) -> [f64; K] {
    let mut y = m[0].map(|m| x[0] * m);
    for i in 1..K {
        for j in 0..K {
            y[j] += x[i] * m[i][j];
        }
    }
    y
}

/// `Σ part(rows)` over the rows of `input`.
fn sum<const K: usize, P: Split>(input: P, part: impl Fn(P) -> Square<K> + Sync) -> Square<K> {
    let threads = threads(input.n_items() * K, SUM_PAR_ENTRIES);
    let blocks = Blocks::new(input, CHUNK / K);
    threads.fold_tree(blocks, |(_, rows)| part(rows), plus)
}

fn plus<const K: usize>(mut a: Square<K>, b: Square<K>) -> Square<K> {
    let entries = a.as_flattened_mut().iter_mut().zip(b.as_flattened());
    entries.for_each(|(a, b)| *a += b);
    a
}

/// `xᵀy` of a chunk. `UPPER` leaves the entries below the diagonal zero, which for `K = 8` is what
/// lets the sums stay in registers.
#[inline(always)]
fn products<const K: usize, const UPPER: bool>(x: &[[f64; K]], y: &[[f64; K]]) -> Square<K> {
    // One sum per entry is a single add chain, bound by the adder's latency where the entries are
    // few: `L` rows are summed side by side.
    #[inline(always)]
    fn lanes<const K: usize, const L: usize, const UPPER: bool>(
        x: &[[f64; K]],
        y: &[[f64; K]],
    ) -> Square<K> {
        let add = |g: &mut Square<K>, x: &[f64; K], y: &[f64; K]| {
            for i in 0..K {
                for j in if UPPER { i } else { 0 }..K {
                    g[i][j] += x[i] * y[j];
                }
            }
        };
        let (mut lanes, mut rest) = ([[[0.0; K]; K]; L], [[0.0; K]; K]);
        let ((x, x_rest), (y, y_rest)) = (x.as_chunks::<L>(), y.as_chunks::<L>());
        for (x, y) in x.iter().zip(y) {
            for l in 0..L {
                add(&mut lanes[l], &x[l], &y[l]);
            }
        }
        let tail = x_rest.iter().zip(y_rest);
        tail.for_each(|(x, y)| add(&mut rest, x, y));
        plus(lanes.into_iter().fold([[0.0; K]; K], plus), rest)
    }
    match K {
        1 => lanes::<K, 8, UPPER>(x, y),
        2 => lanes::<K, 4, UPPER>(x, y),
        3 | 4 => lanes::<K, 2, UPPER>(x, y),
        _ => lanes::<K, 1, UPPER>(x, y),
    }
}

/// `xᵀy`.
pub(super) fn cross<const K: usize>(x: &[[f64; K]], y: &[[f64; K]]) -> Square<K> {
    debug_assert_eq!(x.len(), y.len());
    sum((x, y), |(x, y)| products::<K, false>(x, y))
}

/// The upper triangle of `xᵀx`, or of a symmetric `xᵀp`.
pub(super) fn gram<const K: usize>(x: &[[f64; K]], p: Option<&[[f64; K]]>) -> Square<K> {
    sum((x, p.unwrap_or(x)), |(x, p)| products::<K, true>(x, p))
}

/// [`gram`] of `x`, under `check`.
pub(super) fn gram_checked<const K: usize>(
    x: &[[f64; K]],
    check: Check,
) -> Result<Square<K>, Interruption> {
    let threads = threads(x.len() * K, SUM_PAR_ENTRIES);
    // A pair, as `gram` takes: of one slice, LLVM leaves half the sums of four columns scalar.
    let blocks = Blocks::new((x, x), CHUNK / K);
    let part = |(x, y): (&[_], &[_])| {
        check()?;
        Ok(products::<K, true>(x, y))
    };
    threads.fold_tree(blocks, |(_, rows)| part(rows), |a, b| Ok(plus(a?, b?)))
}

/// `x ← x·t`.
pub(super) fn turn<const K: usize>(x: &mut [[f64; K]], t: &Square<K>) {
    each::<K, _>(x, |x: &mut [[f64; K]]| turn_rows(x, t));
}

/// [`turn`] under `check`.
pub(super) fn turn_checked<const K: usize>(
    x: &mut [[f64; K]],
    t: &Square<K>,
    check: Check,
) -> Result<(), Interruption> {
    try_each::<K, _>(x, check, |_, x: &mut [[f64; K]]| turn_rows(x, t))
}

/// [`turn`] on the calling thread.
pub(super) fn turn_rows<const K: usize>(x: &mut [[f64; K]], t: &Square<K>) {
    x.iter_mut().for_each(|x| *x = row_mul(x, t));
}

/// [`turn`] of `x`, and of `p` alike; returns [`gram`] of the result.
pub(super) fn transform<const K: usize>(
    x: &mut [[f64; K]],
    p: Option<&mut [[f64; K]]>,
    t: &Square<K>,
) -> Square<K> {
    let Some(p) = p else {
        return sum(x, |x: &mut [[f64; K]]| {
            turn_rows(x, t);
            products::<K, true>(x, x)
        });
    };
    sum((x, p), |(x, p): (&mut [[f64; K]], &mut [[f64; K]])| {
        turn_rows(x, t);
        turn_rows(p, t);
        products::<K, true>(x, p)
    })
}

/// `y ← f(y) + x`, for an `f` on runs of rows; leaves `x`.
pub(crate) fn map_add(y: PackMut, f: &(dyn Fn(PackMut) + Sync), x: &mut [f64]) {
    let (n, width) = (y.rows(), y.width());
    let threads = threads(n * width, PAR_ENTRIES);
    let rows = (Chunks::equal(y.into_flat(), n), Chunks::equal(x, n));
    threads.for_each_chunk(rows, (CHUNK / width).max(1), |_, (y, x)| {
        let (y, x) = (y.into_values(), x.into_values());
        f(PackMut::new(y, width));
        y.iter_mut().zip(x).for_each(|(y, x)| *y += *x);
    });
}

/// `⟨x, y⟩`.
pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    cross(x.as_chunks::<1>().0, y.as_chunks::<1>().0)[0][0]
}

/// `‖v‖`; an over/underflowed or subnormal `‖v‖²` pays the max-scaled pass.
pub(super) fn norm(v: &[f64]) -> f64 {
    let sq = dot(v, v);
    match sq.is_normal() {
        true => sq.sqrt(),
        false => super::vec_norm(v),
    }
}

/// `y /= d` without over/underflow unless `y / d` does, to one rounding at `f64::MAX` (`drscl`).
pub(super) fn normalize(y: &mut [f64], d: f64) {
    if d > 0.0 {
        let inv = 1.0 / d;
        each::<1, _>(y, |y: &mut [f64]| match inv.is_normal() {
            true => y.iter_mut().for_each(|y| *y *= inv),
            false => y.iter_mut().for_each(|y| *y /= d),
        });
    }
}
