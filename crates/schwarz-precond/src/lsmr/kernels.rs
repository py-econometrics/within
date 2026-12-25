//! Kernels on `K` columns stored row by row: elementwise updates, and products summed in a tree
//! fixed by the row count, so that no bit depends on the threads.

#[cfg(test)]
mod tests;

use inflight::parallel::{Blocks, Split, Threads};

/// The entries of a `K × K` matrix, `[i][j]`.
pub(super) type Square<const K: usize> = [[f64; K]; K];

/// Rows a thread takes at a time: enough to clear rayon's dispatch, few enough to stay in L1.
const CHUNK: usize = 4096;
/// Below this many entries an elementwise kernel runs on the calling thread: rayon's wake and steal
/// would dominate.
const PAR_ENTRIES: usize = 10_000;
/// Below this many a sum does, whose tree forks more often.
const SUM_PAR_ENTRIES: usize = 1 << 16;
/// Entries [`update`] works on between its two loops, which stay in L1.
const TILE: usize = 512;

fn threads(entries: usize, least: usize) -> Threads {
    match entries >= least {
        true => Threads::All,
        false => Threads::ONE,
    }
}

/// `f(rows)` over the rows of `input`, which hold `K` entries each.
pub(super) fn each<const K: usize, P: Split>(input: P, f: impl Fn(P) + Sync) {
    let threads = threads(input.n_items() * K, PAR_ENTRIES);
    threads.for_each_chunk(input, CHUNK, |_, rows| f(rows));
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
    let blocks = Blocks::new(input, CHUNK);
    threads.fold_tree(blocks, |(_, rows)| part(rows), plus)
}

fn plus<const K: usize>(mut a: Square<K>, b: Square<K>) -> Square<K> {
    let entries = a.as_flattened_mut().iter_mut().zip(b.as_flattened());
    entries.for_each(|(a, b)| *a += b);
    a
}

/// `Σ xᵀy` over the pieces `(x, y)` that `pieces` adds, all but the last of `TILE / K` rows.
#[inline(always)]
fn products<const K: usize>(
    pieces: impl FnOnce(&mut dyn FnMut(&[[f64; K]], &[[f64; K]])),
) -> Square<K> {
    // One sum per entry is a single add chain, bound by the adder's latency where the entries are
    // few: `L` rows are summed side by side.
    #[inline(always)]
    fn lanes<const K: usize, const L: usize>(
        pieces: impl FnOnce(&mut dyn FnMut(&[[f64; K]], &[[f64; K]])),
    ) -> Square<K> {
        let add = |g: &mut Square<K>, x: &[f64; K], y: &[f64; K]| {
            for i in 0..K {
                for j in 0..K {
                    g[i][j] += x[i] * y[j];
                }
            }
        };
        let (mut kept, mut rest) = ([[[0.0; K]; K]; L], [[0.0; K]; K]);
        pieces(&mut |x, y| {
            let ((x, x_rest), (y, y_rest)) = (x.as_chunks::<L>(), y.as_chunks::<L>());
            let mut lanes = kept;
            for (x, y) in x.iter().zip(y) {
                for l in 0..L {
                    add(&mut lanes[l], &x[l], &y[l]);
                }
            }
            kept = lanes;
            let tail = x_rest.iter().zip(y_rest);
            tail.for_each(|(x, y)| add(&mut rest, x, y));
        });
        plus(kept.into_iter().fold([[0.0; K]; K], plus), rest)
    }
    match K {
        1 => lanes::<K, 8>(pieces),
        2 => lanes::<K, 4>(pieces),
        3 | 4 => lanes::<K, 2>(pieces),
        _ => lanes::<K, 1>(pieces),
    }
}

/// `xᵀy`.
pub(super) fn cross<const K: usize>(x: &[[f64; K]], y: &[[f64; K]]) -> Square<K> {
    debug_assert_eq!(x.len(), y.len());
    sum((x, y), |(x, y)| products(|add| add(x, y)))
}

/// `q ← s·q + u·c`, returning the new `qᵀq`.
pub(super) fn update<const K: usize>(
    q: &mut [[f64; K]],
    s: f64,
    u: &[[f64; K]],
    c: &Square<K>,
) -> Square<K> {
    debug_assert_eq!(q.len(), u.len());
    sum((q, u), |(q, u): (&mut [[f64; K]], &[[f64; K]])| {
        products(|add| {
            // Two loops: each keeps its sums in registers, which one doing both does not.
            for (q, u) in q.chunks_mut(TILE / K).zip(u.chunks(TILE / K)) {
                for (q, u) in q.iter_mut().zip(u) {
                    let d = row_mul(u, c);
                    *q = std::array::from_fn(|j| s * q[j] + d[j]);
                }
                add(q, q);
            }
        })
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
    let [[sq]] = update(rows, s, x, &[[1.0]]);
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
