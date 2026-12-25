//! White-box checks on the bidiagonalization itself.

use inflight::parallel::testing::assert_pool_independent;
use rstest::rstest;

use super::{
    adjoint_image, alpha_from_vp, dot, BidiagStep, Bidiagonalization, ModifiedGolubKahan,
    StagedStart, Window,
};
use crate::lsmr::fixtures::{lsmr, one_column, vandermonde_ls, DenseOp, DiagOp};
use crate::lsmr::IdentityOp;
use crate::{MemStack, Operator, Pack, PackMut, SolveError};

/// The unpreconditioned stream from `b`, and its first step.
fn cold_stream<'a, A: Operator>(
    op: &'a A,
    identity: &'a IdentityOp,
    b: &[f64],
    local_size: usize,
) -> Result<(ModifiedGolubKahan<'a, A, IdentityOp>, BidiagStep), SolveError> {
    let staged = StagedStart::cold(op, identity, b, crate::lsmr::vec_norm(b), local_size);
    staged.start()
}

/// A NaN `vp` clamped to α = 0 via `f64::max`; a product bound overflowed to ∞ with `‖v‖`.
#[rstest]
#[case::nan(&[1.0, f64::NAN], &[1.0, 1.0])]
#[case::infinity(&[1.0, f64::INFINITY], &[1.0, 1.0])]
#[case::overflowing_norm(&[-1e302, f64::MAX, f64::MAX], &[1.0, 0.0, 0.0])]
fn alpha_from_vp_rejects_non_finite_pairs(#[case] v: &[f64], #[case] p: &[f64]) {
    assert!(
        matches!(
            alpha_from_vp(v, p).map_err(SolveError::from),
            Err(SolveError::NonFinite { .. })
        ),
        "{v:?}·{p:?} accepted"
    );
}

/// A product bound underflowed to 0.
#[rstest]
#[case::indefinite(&[-1e100], &[1e100])]
#[case::underflowing_bound(&[-2e300, 1e308], &[1e-316, 0.0])]
fn alpha_from_vp_rejects_indefinite_pairs(#[case] v: &[f64], #[case] p: &[f64]) {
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
        if dot(&v, &p) < 0.0 {
            assert_eq!(alpha_from_vp(&v, &p).expect("within √ε"), 0.0);
        }
    }
}

/// `beta == 0.0` and `alpha > 0.0` are both false for NaN; unguarded, it poisons the run.
#[test]
fn a_non_finite_operator_norm_is_an_error() {
    let result = lsmr(&DiagOp(vec![f64::NAN, 1.0]), &[1.0, 1.0], 1e-10, 50, None);
    assert!(matches!(result, Err(SolveError::NonFinite { .. })));
}

/// A finite adjoint keeps `init` clean, so the overflow reaches the `step` guard on β.
#[test]
fn an_overflow_after_initialization_is_an_error() {
    struct OverflowingForward;
    impl Operator for OverflowingForward {
        fn nrows(&self) -> usize {
            2
        }
        fn ncols(&self) -> usize {
            2
        }
        fn apply_with(&self, _x: Pack, y: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
            y.into_flat().fill(f64::MAX);
            Ok(())
        }
        fn apply_adjoint_with(
            &self,
            x: Pack,
            y: PackMut,
            _: &mut MemStack,
        ) -> Result<(), SolveError> {
            let (x, y) = one_column(x, y);
            y.copy_from_slice(x);
            Ok(())
        }
    }
    let identity = IdentityOp { n: 2 };
    let (mut bidiag, first) =
        cold_stream(&OverflowingForward, &identity, &[1.0, 1.0], 0).expect("finite init");
    assert!(first.alpha > 0.0);
    let err = bidiag.step().err().expect("an overflowing β was accepted");
    assert!(
        matches!(&err, SolveError::NonFinite { message, .. } if message.contains("β")),
        "{err}"
    );
}

/// Window smaller than the iteration count: the window must drop its oldest block.
/// We re-run the bidiagonalization manually with the same window and
/// verify the last `local_size` `v` vectors are mutually orthogonal to
/// tighter tolerance than they would be without reorthogonalization.
#[test]
fn local_reorth_keeps_the_window_vectors_orthogonal() {
    let (op, b) = vandermonde_ls();
    let local_size = 3;
    let n_iters = 10;

    // Run the bidiagonalization directly so we can capture v_k after each
    // step. Mirrors the body of `Column::pass` minus the recurrence.
    let collect_vs = |window_size: usize| -> Vec<Vec<f64>> {
        let identity = IdentityOp { n: op.cols };
        let (mut bidiag, _) = cold_stream(&op, &identity, &b, window_size).expect("init");
        let mut vs = vec![bidiag.v().to_vec()];
        for _ in 0..n_iters {
            bidiag.step().expect("step");
            vs.push(bidiag.v().to_vec());
        }
        vs
    };

    let vs_no_reorth = collect_vs(0);
    let vs_windowed = collect_vs(local_size);

    // Compare the maximum |⟨v_i, v_j⟩| over the last `local_size` vectors.
    let max_off_diag = |vs: &[Vec<f64>]| -> f64 {
        let n = vs.len();
        let start = n.saturating_sub(local_size);
        let mut worst: f64 = 0.0;
        for i in start..n {
            for j in (i + 1)..n {
                worst = worst.max(dot(&vs[i], &vs[j]).abs());
            }
        }
        worst
    };

    let drift_no = max_off_diag(&vs_no_reorth);
    let drift_yes = max_off_diag(&vs_windowed);
    assert!(
        drift_yes < drift_no,
        "windowed drift ({drift_yes:e}) should be smaller than \
         unwindowed drift ({drift_no:e})"
    );
    assert!(
        drift_yes < 1e-10,
        "last {local_size} v's not mutually orthogonal: {drift_yes:e}"
    );
}

/// Against the last three blocks, oldest first, with `C = P̃ⱼᵀv` for `v` and `p̃` alike. Integers, so
/// exact; no two of the blocks are alike or orthogonal, so any other order or operand shows.
#[test]
fn a_window_reorthogonalizes_a_block_against_the_last_blocks() {
    let block = |seed: usize| -> Vec<[f64; 2]> {
        let entry = |i: usize| ((i * 5 + seed * 3) % 11) as f64 - 5.0;
        (0..6).map(|i| [entry(2 * i), entry(2 * i + 1)]).collect()
    };
    let held: Vec<_> = (0..4).map(|j| (block(2 * j), block(2 * j + 1))).collect();
    let mut window = Window {
        blocks: Default::default(),
        cap: 3,
    };
    held.iter().for_each(|(v, p)| window.push(v, p));
    let (mut v, mut p) = (block(8), block(9));
    let mut expected = (v.clone(), p.clone());
    for (vj, pj) in &held[1..] {
        let c = |i: usize, j: usize| -> f64 {
            pj.iter().zip(&expected.0).map(|(p, v)| p[i] * v[j]).sum()
        };
        let c = [[c(0, 0), c(0, 1)], [c(1, 0), c(1, 1)]];
        for (x, y) in [(&mut expected.0, vj), (&mut expected.1, pj)] {
            for (x, y) in x.iter_mut().zip(y) {
                *x = [0, 1].map(|j| x[j] - y[0] * c[0][j] - y[1] * c[1][j]);
            }
        }
    }
    window.reorthogonalize(&mut v, &mut p);
    assert_eq!((v, p), expected);
}

/// A solve hides an error in a kept block: its `C` are near zero. Here they are not, and every
/// block held has replaced an older one.
fn check_window_in_any_pool<const K: usize>() {
    let block = |seed: usize| -> Vec<[f64; K]> {
        let entry = |i: usize| ((i * 31 + seed) as f64 * 0.7).sin() / 256.0;
        let row = |i: usize| std::array::from_fn(|j| entry(i * K + j));
        (0..70_001usize.div_ceil(K)).map(row).collect()
    };
    let blocks: Vec<_> = (0..12).map(block).collect();
    assert_pool_independent(|| {
        let mut window = Window {
            blocks: Default::default(),
            cap: 4,
        };
        blocks[..11]
            .windows(2)
            .for_each(|b| window.push(&b[0], &b[1]));
        let (mut v, mut p) = (blocks[11].clone(), blocks[0].clone());
        window.reorthogonalize(&mut v, &mut p);
        [v, p].map(|x| -> Vec<u64> { x.iter().flatten().map(|x| x.to_bits()).collect() })
    });
}

#[test]
fn a_window_gives_the_same_bits_in_any_pool() {
    check_window_in_any_pool::<1>();
    check_window_in_any_pool::<8>();
}

/// A measurement mid-pass leaves every later step as it was, bit for bit.
#[rstest]
#[case::unwindowed(0)]
#[case::reorthogonalized(3)]
fn a_measurement_leaves_the_stream_as_it_was(#[case] local_size: usize) {
    let op = DenseOp::vandermonde(30, 12);
    let identity = IdentityOp { n: op.cols };
    let b: Vec<f64> = (0..op.rows).map(|i| (1.0 + i as f64).ln()).collect();
    let x: Vec<f64> = (0..op.cols).map(|j| 0.1 * j as f64).collect();
    let run = |measure_at: Option<usize>| {
        let (mut bidiag, _) = cold_stream(&op, &identity, &b, local_size).expect("init");
        let mut trace = Vec::new();
        for k in 0..10 {
            if measure_at == Some(k) {
                let mut staged = bidiag.stage(&x, &b).expect("residual");
                staged.unpreconditioned_gradient().expect("gradient");
                bidiag = staged.resume();
            }
            let step = bidiag.step().expect("step");
            trace.push((step.alpha.to_bits(), step.beta.to_bits()));
            trace.extend(bidiag.v().iter().map(|v| (v.to_bits(), 0)));
        }
        trace
    };
    assert_eq!(run(Some(5)), run(None));
}

/// A residual whose `Aᵀr` leaves the range is scaled for its gradient on a buffer of its own: the
/// staged residual stays exact, and the gradient is the one a caller's buffer measures.
#[rstest]
#[case::scaled_up(vec![1e-300, 2e-300, 3e-300], [3e-20, -1e-20, 7e-21])]
#[case::scaled_down(vec![1e308; 3], [4.0, 3.000000000000001e-308, 1e-300])]
fn a_scaled_gradient_keeps_the_staged_residual(#[case] d: Vec<f64>, #[case] b: [f64; 3]) {
    let op = DiagOp(d);
    let identity = IdentityOp { n: 3 };
    let (bidiag, _) = cold_stream(&op, &identity, &b, 0).expect("init");
    let mut staged = bidiag.stage(&[0.0; 3], &b).expect("residual");
    let r = staged.norm();
    let (measured, _) = staged.unpreconditioned_gradient().expect("gradient");

    let (mut unit, mut g) = (vec![0.0; 3], vec![0.0; 3]);
    let mut buf = crate::MemBuffer::new(op.scratch(1));
    let image = adjoint_image(&op, &b, r, Some(&mut unit), &mut g, MemStack::new(&mut buf));
    let image = image.expect("adjoint");
    assert!(image.k != 0, "the fixture reaches the scaled apply");
    assert_eq!((measured / image.norm()).to_f64(), 1.0);
    let staged: Vec<u64> = staged.into_residual().iter().map(|v| v.to_bits()).collect();
    assert_eq!(staged, b.map(f64::to_bits));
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
    fn apply_with(&self, x: Pack, y: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        let (x, y) = one_column(x, y);
        y.fill(self.s * x[0]);
        Ok(())
    }
    fn apply_adjoint_with(&self, u: Pack, x: PackMut, _: &mut MemStack) -> Result<(), SolveError> {
        let (u, x) = one_column(u, x);
        self.adjoint_applies
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        x[0] = self.s * u[0] + self.s * u[1];
        Ok(())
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
