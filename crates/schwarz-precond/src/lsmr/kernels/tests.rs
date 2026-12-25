//! The kernels on a block against the plain loops they stand for, at every shape of the sums: an
//! empty block, a tail shorter than the lanes, several tiles, chunks and threads.

use inflight::parallel::testing::assert_pool_independent;
use rstest::rstest;

use super::{cross, update, zip_rows, Square};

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

fn check<const K: usize>(rows: usize) {
    let (x, y) = (block::<K>(rows, 1), block::<K>(rows, 5));
    assert_eq!(cross(&x, &y), plain(&x, &y), "{K} columns");

    let c: Square<K> = std::array::from_fn(|i| std::array::from_fn(|j| (i * 2 + j) as f64 - 3.0));
    let updated = |x: &[f64; K], y: &[f64; K]| {
        std::array::from_fn(|j| -2.0 * x[j] + (0..K).map(|i| y[i] * c[i][j]).sum::<f64>())
    };
    let expected: Vec<[f64; K]> = x.iter().zip(&y).map(|(x, y)| updated(x, y)).collect();
    let gram = plain(&expected, &expected);
    let mut q = x.clone();
    assert_eq!(update(&mut q, -2.0, &y, &c), gram, "{K} columns");
    assert_eq!(q, expected, "{K} columns");

    let mut q = x;
    zip_rows(&mut q, &y, updated);
    assert_eq!(q, expected, "{K} columns");
}

#[rstest]
fn a_block_gets_what_the_plain_loops_give(#[values(0, 1, 7, 515, 4099, 70_001)] rows: usize) {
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
    let block = |seed: usize| -> Vec<[f64; K]> {
        let entry = |i: usize| ((i * 31 + seed) as f64 * 0.7).sin();
        let row = |i: usize| std::array::from_fn(|j| entry(i * K + j));
        (0..70_001usize.div_ceil(K)).map(row).collect()
    };
    let (x, y) = (block(1), block(5));
    let c = std::array::from_fn(|i| y[i]);
    assert_pool_independent(|| {
        let mut q = x.clone();
        let gram = update(&mut q, 0.3, &y, &c);
        assert_eq!(gram, cross(&q, &q), "{K} columns");
        (
            gram.map(|row| row.map(f64::to_bits)),
            cross(&x, &y).map(|row| row.map(f64::to_bits)),
        )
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
