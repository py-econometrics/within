//! Kernels on `K` columns stored row by row: elementwise updates, and products summed in a tree
//! fixed by the row count, so that no bit depends on the threads.

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use inflight::parallel::{Blocks, Split, Threads};

/// The entries of a `K × K` matrix, `[i][j]`.
pub(super) type Square<const K: usize> = [[f64; K]; K];

/// Entries a thread takes at a time: enough to clear rayon's dispatch, few enough to stay in L1.
const CHUNK: usize = 4096;
/// Below this many entries an elementwise kernel runs on the calling thread: rayon's wake and steal
/// would dominate.
const PAR_ENTRIES: usize = 10_000;
/// Below this many a sum does, whose tree forks more often.
const SUM_PAR_ENTRIES: usize = 1 << 16;
/// Entries [`update`] works on between its two loops, which stay in L1.
const TILE: usize = 512;
/// Chunks between two asks of a [`Stop`], well under a millisecond of work.
const ASKS: usize = 32;

/// Asked every [`ASKS`] chunks of a pass over the rows: once it says yes the rest are skipped, and
/// what the pass leaves and returns is partial.
pub(super) type Stop<'a> = &'a (dyn Fn() -> bool + Sync);

/// Goes through with the pass.
const NEVER: Stop<'static> = &|| false;

fn threads(entries: usize, least: usize) -> Threads {
    match entries >= least {
        true => Threads::All,
        false => Threads::ONE,
    }
}

/// `f(rows)` over the rows of `input`, which hold `K` entries each.
pub(super) fn each<const K: usize, P: Split>(input: P, f: impl Fn(P) + Sync) {
    each_until::<K, _>(input, NEVER, |_, rows| f(rows));
}

/// `f(start, rows)`, as [`each`], under `stop`.
fn each_until<const K: usize, P: Split>(input: P, stop: Stop, f: impl Fn(usize, P) + Sync) {
    let threads = threads(input.n_items() * K, PAR_ENTRIES);
    threads.for_each_chunk(input, CHUNK / K, |mut start, mut rows| {
        while rows.n_items() > 0 && !stop() {
            let n = rows.n_items().min(ASKS * CHUNK / K);
            let (some, rest) = rows.split_at(n);
            f(start, some);
            (start, rows) = (start + n, rest);
        }
    });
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
    stop: Stop,
) {
    each_until::<K, _>(x, stop, |start, rows: &mut [[f64; K]]| {
        for (i, x) in rows.iter_mut().enumerate() {
            *x = columns.map(|column| column.map_or(0.0, |column| column[start + i]));
        }
    });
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
fn sum<const K: usize, P: Split>(
    input: P,
    stop: Stop,
    part: impl Fn(P) -> Square<K> + Sync,
) -> Square<K> {
    let threads = threads(input.n_items() * K, SUM_PAR_ENTRIES);
    let blocks = Blocks::new(input, CHUNK / K);
    let stopped = AtomicBool::new(false);
    let leaf = |(start, rows)| {
        if start % (ASKS * (CHUNK / K)) == 0 && stop() {
            stopped.store(true, Relaxed);
        }
        match stopped.load(Relaxed) {
            true => [[0.0; K]; K],
            false => part(rows),
        }
    };
    threads.fold_tree(blocks, leaf, plus)
}

fn plus<const K: usize>(mut a: Square<K>, b: Square<K>) -> Square<K> {
    let entries = a.as_flattened_mut().iter_mut().zip(b.as_flattened());
    entries.for_each(|(a, b)| *a += b);
    a
}

/// `Σ xᵀy` over the pieces `(x, y)` of a chunk. All but the last are to hold a whole number of
/// lanes, or its cut into pieces changes the rounding. `UPPER` leaves the entries below the diagonal
/// zero, which for `K = 8` is what lets the sums stay in registers.
#[inline(always)]
fn products<'a, const K: usize, const UPPER: bool>(
    pieces: impl Iterator<Item = (&'a [[f64; K]], &'a [[f64; K]])>,
) -> Square<K> {
    // One sum per entry is a single add chain, bound by the adder's latency where the entries are
    // few: `L` rows are summed side by side.
    #[inline(always)]
    fn lanes<'a, const K: usize, const L: usize, const UPPER: bool>(
        pieces: impl Iterator<Item = (&'a [[f64; K]], &'a [[f64; K]])>,
    ) -> Square<K> {
        let add = |g: &mut Square<K>, x: &[f64; K], y: &[f64; K]| {
            for i in 0..K {
                for j in if UPPER { i } else { 0 }..K {
                    g[i][j] += x[i] * y[j];
                }
            }
        };
        let (mut lanes, mut rest) = ([[[0.0; K]; K]; L], [[0.0; K]; K]);
        for (x, y) in pieces {
            let ((x, x_rest), (y, y_rest)) = (x.as_chunks::<L>(), y.as_chunks::<L>());
            for (x, y) in x.iter().zip(y) {
                for l in 0..L {
                    add(&mut lanes[l], &x[l], &y[l]);
                }
            }
            let tail = x_rest.iter().zip(y_rest);
            tail.for_each(|(x, y)| add(&mut rest, x, y));
        }
        plus(lanes.into_iter().fold([[0.0; K]; K], plus), rest)
    }
    match K {
        1 => lanes::<K, 8, UPPER>(pieces),
        2 => lanes::<K, 4, UPPER>(pieces),
        3 | 4 => lanes::<K, 2, UPPER>(pieces),
        _ => lanes::<K, 1, UPPER>(pieces),
    }
}

/// `xᵀy`.
pub(super) fn cross<const K: usize>(x: &[[f64; K]], y: &[[f64; K]]) -> Square<K> {
    debug_assert_eq!(x.len(), y.len());
    sum((x, y), NEVER, |(x, y)| {
        products::<K, false>(std::iter::once((x, y)))
    })
}

/// The upper triangle of `xᵀx`, or of a symmetric `xᵀp`.
pub(super) fn gram<const K: usize>(x: &[[f64; K]], p: Option<&[[f64; K]]>) -> Square<K> {
    gram_until(x, p, NEVER)
}

/// [`gram`] under `stop`.
pub(super) fn gram_until<const K: usize>(
    x: &[[f64; K]],
    p: Option<&[[f64; K]]>,
    stop: Stop,
) -> Square<K> {
    sum((x, p.unwrap_or(x)), stop, |(x, p)| {
        products::<K, true>(std::iter::once((x, p)))
    })
}

/// `x ← x·t`.
pub(super) fn turn<const K: usize>(x: &mut [[f64; K]], t: &Square<K>) {
    turn_until(x, t, NEVER);
}

/// [`turn`] under `stop`.
pub(super) fn turn_until<const K: usize>(x: &mut [[f64; K]], t: &Square<K>, stop: Stop) {
    each_until::<K, _>(x, stop, |_, x: &mut [[f64; K]]| turn_rows(x, t));
}

fn turn_rows<const K: usize>(x: &mut [[f64; K]], t: &Square<K>) {
    x.iter_mut().for_each(|x| *x = row_mul(x, t));
}

/// [`turn`] of `x`, and of `p` alike; returns [`gram`] of the result.
pub(super) fn transform<const K: usize>(
    x: &mut [[f64; K]],
    p: Option<&mut [[f64; K]]>,
    t: &Square<K>,
) -> Square<K> {
    let Some(p) = p else {
        return sum(x, NEVER, |x: &mut [[f64; K]]| {
            turn_rows(x, t);
            products::<K, true>(std::iter::once((&*x, &*x)))
        });
    };
    sum(
        (x, p),
        NEVER,
        |(x, p): (&mut [[f64; K]], &mut [[f64; K]])| {
            turn_rows(x, t);
            turn_rows(p, t);
            products::<K, true>(std::iter::once((&*x, &*p)))
        },
    )
}

/// `q ← s·q + u·c`, returning [`gram`] of the new `q`, under `stop`.
pub(super) fn update<const K: usize>(
    q: &mut [[f64; K]],
    s: f64,
    u: &[[f64; K]],
    c: &Square<K>,
    stop: Stop,
) -> Square<K> {
    debug_assert_eq!(q.len(), u.len());
    sum((q, u), stop, |(q, u): (&mut [[f64; K]], &[[f64; K]])| {
        let tiles = q.chunks_mut(TILE / K).zip(u.chunks(TILE / K));
        // Two loops: each keeps its sums in registers, which one doing both does not.
        products::<K, true>(tiles.map(|(q, u)| {
            for (q, u) in q.iter_mut().zip(u) {
                let d = row_mul(u, c);
                *q = std::array::from_fn(|j| s * q[j] + d[j]);
            }
            (&*q, &*q)
        }))
    })
}

/// `⟨x, y⟩`.
pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    cross(x.as_chunks::<1>().0, y.as_chunks::<1>().0)[0][0]
}

pub(super) fn norm(v: &[f64]) -> f64 {
    norm_from_sq(v, dot(v, v))
}

/// `y ← x + s·y`, returning `‖y‖`.
pub(super) fn xpby_norm(x: &[f64], s: f64, y: &mut [f64]) -> f64 {
    let (rows, x) = (y.as_chunks_mut::<1>().0, x.as_chunks::<1>().0);
    let [[sq]] = update(rows, s, x, &[[1.0]], NEVER);
    norm_from_sq(y, sq)
}

/// `‖v‖` from an unscaled `‖v‖²`; an over/underflowed or subnormal sum pays the max-scaled pass.
fn norm_from_sq(v: &[f64], sq: f64) -> f64 {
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
