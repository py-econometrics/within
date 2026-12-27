//! The kernels on a block against the plain loops they stand for, at every shape of the sums: an
//! empty block, a tail shorter than the lanes, several tiles, chunks and threads.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use inflight::parallel::testing::{assert_pool_independent, in_pool};
use rstest::rstest;

use crate::lsmr::fixtures::noise_rows;

use super::{
    cross, gram, gram_until, transform, turn, turn_until, update, zip_rows, Square, Stop, ASKS,
    CHUNK, NEVER,
};

/// Small integers: every product and sum is exact, so any order gives the same bits.
fn block<const K: usize>(rows: usize, seed: usize) -> Vec<[f64; K]> {
    let entry = |i: usize| ((i * 7 + seed) * 31 % 17) as f64 - 8.0;
    let row = |i: usize| std::array::from_fn(|j| entry(i * K + j));
    (0..rows).map(row).collect()
}

fn plain<const K: usize>(x: &[[f64; K]], y: &[[f64; K]]) -> Square<K> {
    let entry = |i, j| x.iter().zip(y).map(|(x, y)| x[i] * y[j]).sum();
    std::array::from_fn(|i| std::array::from_fn(|j| entry(i, j)))
}

fn upper<const K: usize>(m: Square<K>) -> Square<K> {
    std::array::from_fn(|i| std::array::from_fn(|j| if j < i { 0.0 } else { m[i][j] }))
}

fn check<const K: usize>(rows: usize) {
    let (x, y) = (block::<K>(rows, 1), block::<K>(rows, 5));
    assert_eq!(cross(&x, &y), plain(&x, &y), "{K} columns");

    let c: Square<K> = std::array::from_fn(|i| std::array::from_fn(|j| (i * 2 + j) as f64 - 3.0));
    let updated = |x: &[f64; K], y: &[f64; K]| {
        std::array::from_fn(|j| -2.0 * x[j] + (0..K).map(|i| y[i] * c[i][j]).sum::<f64>())
    };
    let expected: Vec<[f64; K]> = x.iter().zip(&y).map(|(x, y)| updated(x, y)).collect();
    let of_expected = upper(plain(&expected, &expected));
    let mut q = x.clone();
    assert_eq!(
        update(&mut q, -2.0, &y, &c, NEVER),
        of_expected,
        "{K} columns"
    );
    assert_eq!(q, expected, "{K} columns");

    assert_eq!(gram(&x, None), upper(plain(&x, &x)), "{K} columns");
    let turned = |x: &[[f64; K]]| -> Vec<[f64; K]> {
        let entry = |x: &[f64; K], j: usize| (0..K).map(|i| x[i] * c[i][j]).sum();
        x.iter()
            .map(|x| std::array::from_fn(|j| entry(x, j)))
            .collect()
    };
    let (xc, yc) = (turned(&x), turned(&y));
    let [mut q, mut turned] = [x.clone(), x.clone()];
    assert_eq!(transform(&mut q, None, &c), upper(plain(&xc, &xc)));
    turn(&mut turned, &c);
    assert_eq!((&q, &turned), (&xc, &xc), "{K} columns");
    let (mut q, mut p) = (x.clone(), y.clone());
    let of_pair = transform(&mut q, Some(&mut p), &c);
    assert_eq!((of_pair, &q, &p), (upper(plain(&xc, &yc)), &xc, &yc));

    let mut q = x;
    zip_rows(&mut q, &y, updated);
    assert_eq!(q, expected, "{K} columns");
}

#[rstest]
fn a_block_gets_what_the_plain_loops_give(#[values(0, 1, 7, 515, 4099, 10_001)] rows: usize) {
    check::<1>(rows);
    check::<2>(rows);
    check::<3>(rows);
    check::<4>(rows);
    check::<5>(rows);
    check::<6>(rows);
    check::<7>(rows);
    check::<8>(rows);
}

/// On entries whose sums round, no bit depends on the threads, nor on the tiles of [`update`].
fn check_rounding<const K: usize>() {
    let [x, y] = [1, 5].map(|seed| noise_rows::<K>(70_001usize.div_ceil(K), seed));
    let c = std::array::from_fn(|i| y[i]);
    assert_pool_independent(|| {
        let mut q = x.clone();
        let of_q = update(&mut q, 0.3, &y, &c, NEVER);
        assert_eq!(of_q, gram(&q, None), "{K} columns");
        let mut p = y.clone();
        let of_pair = transform(&mut q, Some(&mut p), &c);
        assert_eq!(of_pair, gram(&q, Some(&p)), "{K} columns");
        [of_q, of_pair, cross(&x, &y)].map(|g| g.map(|row| row.map(f64::to_bits)))
    });
}

#[test]
fn no_bit_of_a_sum_depends_on_threads_or_tiles() {
    check_rounding::<1>();
    check_rounding::<2>();
    check_rounding::<3>();
    check_rounding::<4>();
    check_rounding::<5>();
    check_rounding::<6>();
    check_rounding::<7>();
    check_rounding::<8>();
}

#[test]
fn a_stopped_pass_skips_the_rows_after_it() {
    let rows = 40 * CHUNK;
    let (asks, stop_at) = (AtomicUsize::new(0), 1);
    let stop: Stop = &|| asks.fetch_add(1, Relaxed) >= stop_at;
    let (mut x, t) = (vec![[1.0]; rows], [[2.0]]);
    let turned = |x: &[[f64; 1]]| x.iter().filter(|x| x[0] == 2.0).count();
    // On one thread the first ask goes through and the second does not.
    in_pool(1, || turn_until(&mut x, &t, stop));
    assert_eq!(turned(&x), ASKS * CHUNK);
    asks.store(0, Relaxed);
    let [[ones]] = in_pool(1, || gram_until(&vec![[1.0]; rows], None, stop));
    assert_eq!(ones, (ASKS * CHUNK) as f64);
}
