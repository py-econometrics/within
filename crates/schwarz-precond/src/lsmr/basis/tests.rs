//! White-box checks on the orthonormalization.

use rstest::rstest;

use super::*;
use crate::lsmr::fixtures::{assert_close, noise};
use crate::lsmr::kernels::row_mul;

/// [`ortho`] of all columns, under an `M` whose image `x` is as it stands where there is a `p`.
fn ortho_of<const K: usize>(
    x: &mut [[f64; K]],
    p: Option<&mut [[f64; K]]>,
    norm: Option<f64>,
    tau: f64,
) -> Result<Basis<K>, SolveError> {
    let g = gram(x, p.as_deref());
    let mut exact = |_: &[[f64; K]], _: &mut [[f64; K]]| Ok(());
    let metric = p.map(|p| (p, &mut exact as Image<K>));
    ortho(Block::new(x, metric, "α"), K, g, norm, tau)
}

fn alpha<const N: usize>(v: [f64; N], p: [f64; N]) -> Result<f64, SolveError> {
    let (mut v, mut p) = (v.map(|v| [v]), p.map(|p| [p]));
    Ok(ortho_of(&mut v, Some(&mut p), None, 0.0)?.coeff.a[0][0])
}

/// A product bound overflowed to ∞ with `‖v‖`, beside a product in the range or not, or underflowed
/// to 0.
#[rstest]
#[case::overflowing_norm([-1e302, f64::MAX, f64::MAX], [1.0, 0.0, 0.0])]
#[case::overflowing_beside_one([-1.5 * 2f64.powi(1023), 1.5 * 2f64.powi(1023), 0.0], [2f64.powi(-1023), 0.0, 0.0])]
#[case::underflowing_bound([-2e300, 1e308, 0.0], [1e-316, 0.0, 0.0])]
fn an_indefinite_pair_is_refused(#[case] v: [f64; 3], #[case] p: [f64; 3]) {
    assert!(matches!(
        alpha(v, p),
        Err(SolveError::IndefinitePreconditioner { .. })
    ));
}

/// Its square is subnormal.
const T: f64 = f64::from_bits((1023 - 537) << 52);

/// `⟨v, p⟩`, the scaled pair or its re-sum leaves the range where `α` does not. A pair negative within
/// `√ε` is 0.
#[rstest]
#[case::tiny_cosine([1e-158, 0.0, 0.0], [1e-158, 1e170, 0.0], 1e-158)]
#[case::negative_subnormals([T; 3], [1.49 * T, 1.49 * T, -2.9 * T], 0.08f64.sqrt() * T)]
#[case::far_apart([2f64.powi(900), 2f64.powi(-200), 0.0], [0.0, 2f64.powi(-600), 0.0], 2f64.powi(-400))]
#[case::rounded_below_zero([1e-316, 1e-316, 0.0], [1e308, -1.000000000001e308, 0.0], 0.0)]
fn a_pair_keeps_its_length(#[case] v: [f64; 3], #[case] p: [f64; 3], #[case] want: f64) {
    let got = alpha(v, p).unwrap();
    assert!((got - want).abs() <= 1e-10 * want, "{got:e}");
}

/// Remainders against the earlier columns over twelve decades, squares out of the double range: the
/// directions kept are orthonormal to rounding and reproduce the block. Of two columns the second is
/// found with ten digits, and one more round finds the others.
#[rstest]
fn ortho_measures_remainders_the_gram_matrix_cannot(
    #[values(1e-200, 1e200)] scale: f64,
    #[values((2, 2), (6, 4))] (width, directions): (usize, usize),
) {
    let entry = noise(170);
    let row = |i: usize| {
        let [a, b, c, d, e] = std::array::from_fn(|j| entry(5 * i + j));
        let row = [
            a,
            a + 2e-3 * b,
            a + 1e-8 * c,
            a + 1e-12 * d,
            -2.0 * a,
            1e-17 * e,
        ];
        std::array::from_fn(|j| if j < width { row[j] } else { 0.0 })
    };
    let original: Vec<[f64; 6]> = (0..500).map(row).collect();
    let mut x: Vec<_> = original.iter().map(|x| x.map(|x| scale * x)).collect();
    let basis = ortho_of(&mut x, None, Some(scale), 1e-14).unwrap();
    let g = transform(&mut x, None, &basis.t().a);
    assert_close(&g, &Mat::<6>::diagonal(directions, 1.0).a, 1e-13);
    let back = basis.coeff.a.map(|row| row.map(|r| r / scale));
    let back: Vec<_> = x.iter().map(|q| row_mul(q, &back)).collect();
    assert_close(&back, &original, 1e-13);
}

/// A gradient the metric hides is reported at its own scale.
#[test]
fn a_block_without_directions_stays_as_given() {
    let (mut x, mut p) = ([[1.0], [-1.0]], [[1.0], [1.0]]);
    let basis = ortho_of(&mut x, Some(&mut p), None, 0.0).unwrap();
    assert_eq!((basis.coeff.r, x, p), (0, [[1.0], [-1.0]], [[1.0], [1.0]]));
}

/// Both columns have a positive `⟨x, p⟩`; the remainder of one against the other has not.
#[test]
fn a_block_shows_an_indefinite_metric_its_columns_hide() {
    let (mut x, mut p) = ([[1.0, 2.0], [0.0, -0.5]], [[1.0, 2.0], [0.0, 1.0]]);
    let basis = ortho_of(&mut x, Some(&mut p), Some(0.0), 1e-10);
    assert!(matches!(
        basis,
        Err(SolveError::IndefinitePreconditioner { .. })
    ));
}

/// A column that is rounding has a sign that says nothing about the metric.
#[test]
fn a_negative_column_below_its_threshold_is_dropped() {
    let (mut x, mut p) = ([[1.0, 0.0], [0.0, -1e-20]], [[1.0, 0.0], [0.0, 1e-20]]);
    let basis = ortho_of(&mut x, Some(&mut p), Some(0.0), 1e-10).unwrap();
    assert_eq!(basis.coeff.a, [[1.0, 0.0], [0.0, 0.0]]);
}

#[test]
fn a_non_finite_refresh_is_an_error() {
    let mut image = |_: &[[f64; 1]], x: &mut [[f64; 1]]| {
        x.fill([f64::NAN]);
        Ok(())
    };
    let (mut x, mut p) = ([[-1.0]], [[1.0]]);
    let got = metric_norm(Block::new(&mut x, Some((&mut p, &mut image)), "α"));
    assert!(matches!(got, Err(SolveError::NonFinite { .. })));
}
