//! White-box checks on the kernels.

use crate::{Pack, PackMut};
use rstest::rstest;

use super::{adjoint_image, alpha_from_vp, dot, par_dot};
use crate::lsmr::fixtures::DiagOp;
use crate::{MemStack, Operator, SolveError};

/// A NaN `vp` clamped to α = 0 via `f64::max`; a product bound overflowed to ∞ or underflowed to 0.
#[rstest]
#[case::nan(&[1.0, f64::NAN], &[1.0, 1.0])]
#[case::infinity(&[1.0, f64::INFINITY], &[1.0, 1.0])]
#[case::indefinite(&[-1e100], &[1e100])]
#[case::overflowing_bound(&[-1e302, f64::MAX, f64::MAX], &[1.0, 0.0, 0.0])]
#[case::underflowing_bound(&[-2e300, 1e308], &[1e-316, 0.0])]
fn alpha_from_vp_rejects_non_finite_and_indefinite_pairs(#[case] v: &[f64], #[case] p: &[f64]) {
    assert!(
        matches!(
            alpha_from_vp(v, p).map_err(SolveError::from),
            Err(SolveError::InvalidInput { .. })
        ),
        "{v:?}·{p:?} accepted"
    );
}

#[rstest]
#[case::unit_scale(&[1.0, 1.0], &[1.0, -1.0 - 1e-12])]
#[case::tiny_scale(&[1e-100, 1e-100], &[1e-100, -1.000000000001e-100])]
#[case::extreme_scales(&[1e-316, 1e-316], &[1e308, -1.000000000001e308])]
fn alpha_from_vp_clamps_a_pair_within_root_epsilon(#[case] v: &[f64], #[case] p: &[f64]) {
    assert_eq!(alpha_from_vp(v, p).expect("within √ε"), 0.0, "{v:?}·{p:?}");
}

/// `cos(v, p̃) ≈ 1e-328` underflows a re-sum normalized to 1, though `α ≈ 1e-158` does not.
#[test]
fn a_tiny_cosine_keeps_its_gradient_length() {
    let alpha = alpha_from_vp(&[1e-158, 0.0], &[1e-158, 1e170]).expect("positive pair");
    assert!((alpha / 1e-158 - 1.0).abs() < 1e-12, "{alpha:e}");
}

/// A `vp` whose terms round to subnormals takes its sign from the scaled re-sum.
#[test]
fn a_negative_subnormal_pair_keeps_its_gradient_length() {
    let t = 2f64.powi(-537);
    let alpha = alpha_from_vp(&[t; 3], &[1.49 * t, 1.49 * t, -2.9 * t]).expect("positive pair");
    assert!(
        (alpha / (0.08f64.sqrt() * t) - 1.0).abs() < 1e-10,
        "{alpha:e}"
    );
}

/// A `vp` rounded below zero is 0 however the fallback's normalized re-sum rounds.
#[test]
fn a_negatively_rounded_pair_clamps_however_the_resum_rounds() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut draw = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for _ in 0..40 {
        // Longer than one 4096-item block, so `vp` and the re-sum associate differently.
        let v: Vec<f64> = (0..20_000).map(|_| draw()).collect();
        let mut p: Vec<f64> = (0..20_000).map(|_| draw()).collect();
        let c = dot(&v, &p) / dot(&v, &v);
        p.iter_mut().zip(&v).for_each(|(pi, vi)| *pi -= c * vi);
        if par_dot(&v, &p) < 0.0 {
            assert_eq!(alpha_from_vp(&v, &p).expect("within √ε"), 0.0);
        }
    }
}

/// A vector whose `Aᵀ` image leaves the range is scaled for it, on a buffer of the kernel's own
/// or on the caller's: both measure the same image.
#[rstest]
#[case::scaled_up(vec![1e-300, 2e-300, 3e-300], [3e-20, -1e-20, 7e-21])]
#[case::scaled_down(vec![1e308; 3], [4.0, 3.000000000000001e-308, 1e-300])]
fn a_scaled_image_measures_the_same_on_either_buffer(#[case] d: Vec<f64>, #[case] b: [f64; 3]) {
    let op = DiagOp(d);
    let r = crate::lsmr::vec_norm(&b);
    let mut buf = crate::MemBuffer::new(op.scratch(1));
    let (mut unit, mut g) = (vec![0.0; 3], vec![0.0; 3]);
    let own = adjoint_image(&op, &b, r, None, &mut g, MemStack::new(&mut buf)).expect("adjoint");
    let lent = adjoint_image(&op, &b, r, Some(&mut unit), &mut g, MemStack::new(&mut buf));
    let lent = lent.expect("adjoint");
    assert!(lent.k != 0, "the fixture reaches the scaled apply");
    assert_eq!((own.norm() / lent.norm()).to_f64(), 1.0);
}

/// `A = s·[1; 1]`, counting its `Aᵀ` applies.
struct CountedColumn {
    s: f64,
    adjoint_applies: std::sync::atomic::AtomicUsize,
}

impl Operator for CountedColumn {
    fn nrows(&self) -> usize {
        2
    }
    fn ncols(&self) -> usize {
        1
    }
    fn scratch(&self, width: usize) -> crate::StackReq {
        Pack::by_column_scratch(width, self.ncols(), self.nrows(), crate::StackReq::EMPTY)
    }
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        x.by_column(y, stack, |x, y, _| {
            y.fill(self.s * x[0]);
            Ok(())
        })
    }
    fn apply_adjoint_with(
        &self,
        u: Pack,
        x: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        u.by_column(x, stack, |u, x, _| {
            self.adjoint_applies
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            x[0] = self.s * u[0] + self.s * u[1];
            Ok(())
        })
    }
}

/// Scaled down, an exactly zero image stays zero, so `‖rhs‖ ≥ 2` measures it in one apply. Scaled
/// up, a zero image may be an underflow the second apply brings back.
#[rstest]
#[case::exact_zero_above_one(1.0, [3.0, -3.0], 1, false)]
#[case::underflow_below_one(1e-320, [3e-20, 1e-20], 2, true)]
fn a_zero_image_is_applied_again_only_where_scaling_recovers_it(
    #[case] s: f64,
    #[case] rhs: [f64; 2],
    #[case] applies: usize,
    #[case] nonzero: bool,
) {
    let op = CountedColumn {
        s,
        adjoint_applies: 0.into(),
    };
    let mut g = [0.0];
    let mut buf = crate::MemBuffer::new(op.scratch(1));
    let rhs_norm = crate::lsmr::vec_norm(&rhs);
    let image = adjoint_image(&op, &rhs, rhs_norm, None, &mut g, MemStack::new(&mut buf));
    let image = image.expect("adjoint");
    assert_eq!(op.adjoint_applies.into_inner(), applies);
    assert_eq!(image.g_norm > 0.0, nonzero);
}

/// Scaled up, an image that overflows only overflows further: `A = f64::MAX·[1; 1]` and
/// `rhs = (0.6, 0.6)` give a non-finite `Aᵀ rhs` in one apply.
#[test]
fn a_non_finite_image_below_unit_norm_takes_one_apply() {
    let op = CountedColumn {
        s: f64::MAX,
        adjoint_applies: 0.into(),
    };
    let rhs = [0.6, 0.6];
    let mut g = [0.0];
    let mut buf = crate::MemBuffer::new(op.scratch(1));
    let rhs_norm = crate::lsmr::vec_norm(&rhs);
    let image = adjoint_image(&op, &rhs, rhs_norm, None, &mut g, MemStack::new(&mut buf));
    let image = image.expect("adjoint");
    assert!(!image.norm().to_f64().is_finite());
    assert_eq!(op.adjoint_applies.into_inner(), 1);
}

/// Scaled down, a finite subnormal image only loses digits: `A = 2⁻¹⁰⁷⁴·[1; 1]` and `rhs = (3, 0)`
/// give `Aᵀ rhs = 3·2⁻¹⁰⁷⁴` exactly in one apply, where `Aᵀ(rhs/2)` rounds `1.5·2⁻¹⁰⁷⁴` to
/// `2·2⁻¹⁰⁷⁴`, so the scaled apply returns `4·2⁻¹⁰⁷⁴`.
#[test]
fn a_finite_subnormal_image_is_kept_above_unit_norm() {
    let op = CountedColumn {
        s: f64::from_bits(1),
        adjoint_applies: 0.into(),
    };
    let rhs = [3.0, 0.0];
    let mut g = [0.0];
    let mut buf = crate::MemBuffer::new(op.scratch(1));
    let rhs_norm = crate::lsmr::vec_norm(&rhs);
    let image = adjoint_image(&op, &rhs, rhs_norm, None, &mut g, MemStack::new(&mut buf));
    let image = image.expect("adjoint");
    assert_eq!(image.norm().to_f64().to_bits(), 3);
    assert_eq!(op.adjoint_applies.into_inner(), 1);
}
