use rstest::rstest;

use super::*;

/// A step under no `‖Â‖` estimate, which refuses none.
fn stepped<const K: usize>(beta: Mat<K>, alpha: Mat<K>) -> BidiagStep<K> {
    let norm = 0.0;
    BidiagStep { beta, alpha, norm }
}

/// `K` columns on a block bidiagonal `A` whose bases are unit vectors, `widths` of them in each block
/// of `U` and of `V`: after each step the estimates are what `x` gives, and `x` minimizes `‖Aᵀr‖`
/// over the steps' space.
fn check<const K: usize>(widths: [[usize; 2]; 5]) {
    let start = |k: usize, side: usize| widths[..k].iter().map(|w| w[side]).sum::<usize>();
    let entry = |i: usize, j: usize| ((i * 7 + j * 13 + 3) as f64 * 1.7).sin();
    let on_diagonal = |i, j| if i == j { 3.0 } else { 0.0 };
    let block = |k: usize, l: usize| {
        Mat::<K>::new(widths[k][0], widths[l][1], |i, j| {
            entry(start(k, 0) + i, start(l, 1) + j) + on_diagonal(i, j)
        })
    };
    let (m, n) = (start(5, 0), start(5, 1));
    // `A` by rows, `α_k` on its diagonal and `β_{k+1}` below.
    let mut a = vec![vec![0.0; n]; m];
    for k in 0..5usize {
        for l in k.saturating_sub(1)..=k {
            let b = block(k, l);
            for i in 0..b.r {
                (0..b.c).for_each(|j| a[start(k, 0) + i][start(l, 1) + j] = b.a[i][j]);
            }
        }
    }
    let rows = |k: usize| -> Vec<[f64; K]> {
        let one =
            |i: usize, j: usize| f64::from(u8::from(j < widths[k][1] && i == start(k, 1) + j));
        (0..n).map(|i| std::array::from_fn(|j| one(i, j))).collect()
    };
    let beta = Mat::<K>::new(widths[0][0], K, |i, j| {
        (entry(i, j * j) + on_diagonal(i, j)) * 10f64.powi(j as i32 * 3)
    });
    let norm = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
    let transposed = |v: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|j| (0..m).map(|i| a[i][j] * v[i]).sum())
            .collect()
    };

    let mut recurrence = Recurrence::start(&stepped(beta, block(0, 0)));
    let mut solution = SolutionState::init(&rows(0));
    for k in 1..5 {
        let step = recurrence
            .step(&stepped(block(k, k - 1), block(k, k)))
            .unwrap();
        solution.update(&rows(k), &step);
        for j in 0..K {
            let x: Vec<f64> = solution.x.iter().map(|x| x[j]).collect();
            assert!(x[start(k, 1)..].iter().all(|&x| x == 0.0));
            let b = |i: usize| if i < beta.r { beta.a[i][j] } else { 0.0 };
            let ax = |i: usize| a[i].iter().zip(&x).map(|(a, x)| a * x).sum::<f64>();
            let r: Vec<f64> = (0..m).map(|i| b(i) - ax(i)).collect();
            let g = transposed(&r);
            let b_norm = beta.norms()[j];
            assert!((step.residual[j] * b_norm - norm(&r)).abs() < 1e-12 * b_norm);
            assert!((step.normar[j] * b_norm - norm(&g)).abs() < 1e-11 * b_norm);
            // `AᵀA` times the gradient vanishes on the space.
            let ag: Vec<f64> = (0..m)
                .map(|i| (0..n).map(|l| a[i][l] * g[l]).sum())
                .collect();
            assert!(
                norm(&transposed(&ag)[..start(k, 1)]) < 1e-10 * b_norm,
                "step {k}, column {j}"
            );
        }
    }
}

#[test]
fn a_block_takes_the_steps_of_lsmr() {
    check::<1>([[1, 1]; 5]);
    check::<3>([[3, 3], [3, 3], [3, 2], [2, 2], [2, 0]]);
    check::<5>([[4, 4], [4, 3], [3, 3], [3, 3], [0, 0]]);
    check::<8>([[8, 8]; 5]);
}

/// `(a, b)` turns into `(r, 0)` and `(1, 2)` with it, whatever the scale of the pair.
#[rstest]
#[case::subnormal_pair(f64::from_bits(1), f64::from_bits(1), [3.0, 1.0].map(|x| x / 2f64.sqrt()))]
#[case::underflowing_sine(-2f64.powi(500), 2f64.powi(-600), [-1.0, -2.0])]
#[case::overflowing_squares(1e308, 1e300, [1.0 + 2e-8, 2.0 - 1e-8])]
fn a_rotation_is_one_at_any_scale(#[case] a: f64, #[case] b: f64, #[case] want: [f64; 2]) {
    let stack = Mat::<2>::new(2, 2, |i, j| [[a, 1.0], [b, 2.0]][i][j]).over(&Mat::zeros(0, 2));
    let (g, r) = stack.qr();
    let turned = g.turn(stack).0;
    assert_eq!([turned.a[0][1], turned.a[1][1]], [r.a[0][1], r.a[1][1]]);
    assert!((r.a[0][1] - want[0]).abs() < 1e-15 && (r.a[1][1] - want[1]).abs() < 1e-15);
}

/// The factors of the residual leave the range, the residual does not.
#[test]
fn a_residual_is_read_where_its_factors_leave_the_range() {
    let one = |x: f64| Mat::<1>::diagonal(1, x);
    let (tiny, d) = (|k: i32| 2f64.powi(-k), 5.0 * f64::from_bits(1 << 45));
    let second = |alpha: [f64; 3], beta: [f64; 2]| {
        let mut recurrence = Recurrence::start(&stepped(one(1.0), one(alpha[0])));
        recurrence
            .step(&stepped(one(beta[0]), one(alpha[1])))
            .unwrap();
        let step = recurrence
            .step(&stepped(one(beta[1]), one(alpha[2])))
            .unwrap();
        step.residual[0]
    };
    let far = second([3.0, 5.0 * d, f64::from_bits(1 << 14)], [4.0, 4.0 * d]);
    assert!((far - 0.64).abs() < 1e-15);
    let falling = second(
        [tiny(900), tiny(960), tiny(920)],
        [tiny(980) * (1.0 + tiny(41)), tiny(1020)],
    );
    assert!((falling / 7.523163845266061e-37 - 1.0).abs() < 1e-9);

    // `β₂` is singular but for its last digits.
    let unit = |d: f64| Mat::<2>::diagonal(2, d);
    for (alpha, d) in [(tiny(940), tiny(420)), (tiny(980), tiny(440))] {
        let beta = Mat::new(2, 2, |i, j| [[d, 2f64.powi(100)], [0.0, d]][i][j]);
        let mut recurrence = Recurrence::start(&stepped(unit(1.0), unit(alpha)));
        let step = recurrence.step(&stepped(beta, unit(1.0))).unwrap();
        assert!(step.residual.iter().all(|r| (r - 1.0).abs() < 1e-15));
    }
}
