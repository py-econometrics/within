//! The kernels on a block against the plain loops they stand for, at every shape of the sums: an
//! empty block, a tail shorter than the lanes, several tiles, chunks and threads.

use rstest::rstest;

use super::{cross, row_mul, update, zip_rows, Square};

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
    zip_rows(&mut q, &y, |x, y| {
        let d = row_mul(y, &c);
        std::array::from_fn(|j| -2.0 * x[j] + d[j])
    });
    assert_eq!(q, expected, "{K} columns");
}

#[rstest]
fn a_block_gets_what_the_plain_loops_give(#[values(0, 1, 7, 515, 4099, 70_001)] rows: usize) {
    check::<1>(rows);
    check::<2>(rows);
    check::<3>(rows);
    check::<4>(rows);
    check::<5>(rows);
    check::<8>(rows);
}
