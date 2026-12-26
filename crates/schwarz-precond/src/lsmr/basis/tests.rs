//! White-box checks on the orthonormalization.

use rstest::rstest;

use super::*;
use crate::lsmr::fixtures::noise;
use crate::lsmr::kernels::row_mul;

fn plain<const K: usize>(x: &mut [[f64; K]]) -> Block<'_, K> {
    Block::new(x, None, "β")
}

fn paired<'a, const K: usize>(
    x: &'a mut [[f64; K]],
    p: &'a mut [[f64; K]],
    image: Image<'a, K>,
) -> Block<'a, K> {
    Block::new(x, Some((p, image)), "α")
}

/// An image that is `x` as it stands.
fn exact<const K: usize>(_: &[[f64; K]], _: &mut [[f64; K]]) -> Result<(), SolveError> {
    Ok(())
}

fn alpha(v: &[f64], p: &[f64]) -> Result<f64, SolveError> {
    let tall = |x: &[f64]| x.iter().map(|&x| [x]).collect::<Vec<_>>();
    metric_norm(paired(&mut tall(v), &mut tall(p), &mut exact))
}

fn column(rows: usize, seed: usize) -> Vec<f64> {
    (0..rows).map(noise(seed)).collect()
}

/// A NaN `vp` clamped to α = 0 via `f64::max`.
#[rstest]
#[case::nan(&[1.0, f64::NAN], &[1.0, 1.0])]
#[case::infinity(&[1.0, f64::INFINITY], &[1.0, 1.0])]
fn metric_norm_rejects_non_finite_pairs(#[case] v: &[f64], #[case] p: &[f64]) {
    assert!(
        matches!(alpha(v, p), Err(SolveError::NonFinite { .. })),
        "{v:?}·{p:?} accepted"
    );
}

/// A product bound overflowed to ∞ with `‖v‖`, or underflowed to 0.
#[rstest]
#[case::indefinite(&[-1e100], &[1e100])]
#[case::overflowing_norm(&[-1e302, f64::MAX, f64::MAX], &[1.0, 0.0, 0.0])]
#[case::underflowing_bound(&[-2e300, 1e308], &[1e-316, 0.0])]
fn metric_norm_rejects_indefinite_pairs(#[case] v: &[f64], #[case] p: &[f64]) {
    assert!(
        matches!(alpha(v, p), Err(SolveError::InvalidInput { .. })),
        "{v:?}·{p:?} accepted"
    );
}

#[rstest]
#[case::unit_scale(&[1.0, 1.0], &[1.0, -1.0 - 1e-12])]
#[case::tiny_scale(&[1e-100, 1e-100], &[1e-100, -1.000000000001e-100])]
#[case::extreme_scales(&[1e-316, 1e-316], &[1e308, -1.000000000001e308])]
fn metric_norm_clamps_a_pair_within_root_epsilon(#[case] v: &[f64], #[case] p: &[f64]) {
    assert_eq!(alpha(v, p).expect("within √ε"), 0.0, "{v:?}·{p:?}");
}

/// `cos(v, p̃) ≈ 1e-328` underflows a re-sum normalized to 1, though `α ≈ 1e-158` does not.
#[test]
fn a_tiny_cosine_keeps_its_gradient_length() {
    let got = alpha(&[1e-158, 0.0], &[1e-158, 1e170]).expect("positive pair");
    assert!((got / 1e-158 - 1.0).abs() < 1e-12, "{got:e}");
}

/// A `vp` whose terms round to subnormals takes its sign from the scaled re-sum.
#[test]
fn a_negative_subnormal_pair_keeps_its_gradient_length() {
    let t = 2f64.powi(-537);
    let got = alpha(&[t; 3], &[1.49 * t, 1.49 * t, -2.9 * t]).expect("positive pair");
    assert!((got / (0.08f64.sqrt() * t) - 1.0).abs() < 1e-10, "{got:e}");
}

fn tall<const K: usize>(columns: &[Vec<f64>]) -> Vec<[f64; K]> {
    (0..columns[0].len())
        .map(|i| std::array::from_fn(|j| columns.get(j).map_or(0.0, |c| c[i])))
        .collect()
}

/// Columns whose remainders against the earlier ones span twelve decades, squares in the double range
/// or not: every direction kept is orthonormal to rounding and the factorization reproduces the block.
#[rstest]
fn ortho_measures_remainders_the_gram_matrix_cannot(
    #[values(1.0, 1e60, 1e-200, 1e200)] scale: f64,
) {
    let rows = 500;
    let base: Vec<Vec<f64>> = (0..5).map(|j| column(rows, 170 + j)).collect();
    let add = |a: &[f64], b: &[f64], eps: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + eps * y).collect()
    };
    let columns = vec![
        base[0].clone(),
        add(&base[0], &base[1], 2e-3),
        add(&base[0], &base[2], 1e-8),
        add(&base[0], &base[3], 1e-12),
        base[0].iter().map(|v| -2.0 * v).collect(),
        base[4].iter().map(|v| 1e-17 * v).collect(),
    ];
    let original = tall::<6>(&columns);
    let mut x: Vec<_> = original.iter().map(|x| x.map(|x| scale * x)).collect();
    let g = gram(&x, None);
    let basis = ortho(plain(&mut x), 6, g, Some(scale), 1e-14).unwrap();
    assert_eq!(
        basis.coeff.r, 4,
        "the multiple and the column far below the floor are dropped"
    );
    let g = transform(&mut x, None, &basis.t().a);
    for (i, row) in g.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate() {
            let want = f64::from(u8::from(i == j && i < 4));
            assert!((entry - want).abs() <= 1e-13, "QᵀQ[{i}][{j}] = {entry}");
        }
    }
    let back = basis.coeff.a.map(|row| row.map(|r| r / scale));
    for (q, want) in x.iter().zip(&original) {
        let got = row_mul(q, &back);
        for j in 0..6 {
            assert!(
                (got[j] - want[j]).abs() <= 1e-13,
                "{} vs {}",
                got[j],
                want[j]
            );
        }
    }
}

/// The Gram matrix shows this remainder with ten digits: one more round finds the others.
#[test]
fn a_direction_found_with_few_digits_takes_another_round() {
    let [a, b] = [column(500, 1), column(500, 2)];
    let near = a.iter().zip(&b).map(|(a, b)| a + 2e-3 * b).collect();
    let mut x = tall::<2>(&[a, near]);
    let g = gram(&x, None);
    let basis = ortho(plain(&mut x), 2, g, None, 1e-14).unwrap();
    let [[aa, ab], [_, bb]] = transform(&mut x, None, &basis.t().a);
    let off = (aa - 1.0).abs().max(ab.abs()).max((bb - 1.0).abs());
    assert!(off <= 1e-13, "{off:e}");
}

/// Lifted for the second column's squares, the first pair would leave the range at its larger half.
#[test]
fn a_pair_far_apart_is_lifted_within_the_range() {
    let [far, small] = [2f64.powi(900), 2f64.powi(-400)];
    let (mut x, mut p) = ([[far, 0.0], [0.0, small]], [[1.0 / far, 0.0], [0.0, small]]);
    let g = gram(&x, Some(&p));
    let basis = ortho(paired(&mut x, &mut p, &mut exact), 2, g, Some(0.0), 0.0).unwrap();
    let mut sizes = basis.coeff.norms();
    sizes.sort_by(f64::total_cmp);
    assert_eq!(sizes, [small, 1.0]);
}

/// A gradient the metric hides is reported at its own scale.
#[test]
fn a_block_without_directions_stays_as_given() {
    let (mut x, mut p) = ([[1.0], [-1.0]], [[1.0], [1.0]]);
    let basis = ortho(paired(&mut x, &mut p, &mut exact), 1, [[0.0]], None, 0.0).unwrap();
    assert_eq!(basis.coeff.r, 0);
    assert_eq!((x, p), ([[1.0], [-1.0]], [[1.0], [1.0]]));
}

/// Both columns have a positive `⟨x, p⟩`; the remainder of one against the other has not.
#[test]
fn a_block_shows_an_indefinite_metric_its_columns_hide() {
    let mut image = |p: &[[f64; 2]], x: &mut [[f64; 2]]| {
        (x[0], x[1]) = (p[0], p[1].map(|p| -0.5 * p));
        Ok(())
    };
    let mut p = [[1.0, 2.0], [0.0, 1.0]];
    let mut x = p;
    image(&p, &mut x).unwrap();
    let g = gram(&x, Some(&p));
    let basis = ortho(paired(&mut x, &mut p, &mut image), 2, g, Some(0.0), 1e-10);
    assert!(matches!(basis, Err(SolveError::InvalidInput { .. })));
}

/// A column that is rounding has a sign that says nothing about the metric.
#[test]
fn a_negative_column_below_its_threshold_is_dropped() {
    let (mut x, mut p) = ([[1.0, 0.0], [0.0, -1e-20]], [[1.0, 0.0], [0.0, 1e-20]]);
    let g = gram(&x, Some(&p));
    let basis = ortho(paired(&mut x, &mut p, &mut exact), 2, g, Some(0.0), 1e-10).unwrap();
    assert_eq!(basis.coeff.a, [[1.0, 0.0], [0.0, 0.0]]);
}

#[test]
fn a_non_finite_refresh_is_an_error() {
    let mut image = |_: &[[f64; 1]], x: &mut [[f64; 1]]| {
        x.fill([f64::NAN]);
        Ok(())
    };
    let (mut x, mut p) = ([[-1.0]], [[1.0]]);
    let basis = ortho(paired(&mut x, &mut p, &mut image), 1, [[-1.0]], None, 0.0);
    assert!(matches!(basis, Err(SolveError::NonFinite { .. })));
}
