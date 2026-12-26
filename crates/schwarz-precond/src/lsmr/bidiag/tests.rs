//! White-box checks on the bidiagonalization itself.

use inflight::parallel::testing::assert_pool_independent;
use rstest::rstest;

use super::*;
use crate::lsmr::fixtures::{jacobi, lsmr, noise, one_column, vandermonde_ls, DenseOp, DiagOp};
use crate::lsmr::kernels::dot;
use crate::lsmr::mat::norms;
use crate::lsmr::recurrence::{Recurrence, SolutionState};
use crate::lsmr::IdentityOp;
use crate::{Pack, PackMut};

/// The unpreconditioned stream from `b`, and its first step.
fn cold_stream<'a, A: Operator>(
    op: &'a A,
    identity: &'a IdentityOp,
    b: &[f64],
    local_size: usize,
) -> Result<(ModifiedGolubKahan<'a, A, IdentityOp, 1>, BidiagStep<1>), SolveError> {
    let staged = StagedStart::cold(op, identity, b, crate::lsmr::vec_norm(b), local_size);
    staged.start()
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
    assert!(first.alpha.a[0][0] > 0.0);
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
        let mut vs = vec![bidiag.v().as_flattened().to_vec()];
        for _ in 0..n_iters {
            bidiag.step().expect("step");
            vs.push(bidiag.v().as_flattened().to_vec());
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

/// Against the last three blocks, oldest first, kept as `P̃ⱼ = p·t`, with `C = P̃ⱼᵀv` for `v` and `p̃`
/// alike. Integers, so exact; no two of the blocks are alike or orthogonal, so any other order or
/// operand shows.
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
    let t = Mat::new(2, 2, |i, j| [[2.0, 1.0], [0.0, 1.0]][i][j]);
    held.iter().for_each(|(v, p)| window.push(v, p, &t.a));
    let (mut v, mut p) = (block(8), block(9));
    let mut expected = (v.clone(), p.clone());
    for (vj, pj) in &held[1..] {
        let pj = &times(pj, &t);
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
            .for_each(|b| window.push(&b[0], &b[1], &Mat::diagonal(K, 1.0).a));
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
            trace.push((step.alpha.a[0][0].to_bits(), step.beta.a[0][0].to_bits()));
            trace.extend(bidiag.v().iter().map(|[v]| (v.to_bits(), 0)));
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

fn dense(rows: usize, cols: usize) -> DenseOp {
    let data = (0..rows * cols).map(noise(1)).collect();
    DenseOp { rows, cols, data }
}

fn rhs<const K: usize>(rows: usize) -> Vec<[f64; K]> {
    let entry = noise(2);
    let row = |i: usize| std::array::from_fn(|j| entry(i * K + j));
    (0..rows).map(row).collect()
}

fn applied<const K: usize>(op: &impl Operator, x: &[[f64; K]], adjoint: bool) -> Vec<[f64; K]> {
    let mut stack = MemBuffer::new(op.scratch(K));
    let (rows, stack) = (|n| vec![[0.0; K]; n], MemStack::new(&mut stack));
    if adjoint {
        let mut y = rows(op.ncols());
        op.apply_adjoint_with(x.into(), (&mut y[..]).into(), stack)
            .unwrap();
        return y;
    }
    let mut y = rows(op.nrows());
    op.apply_with(x.into(), (&mut y[..]).into(), stack).unwrap();
    y
}

/// `x·m`.
fn times<const K: usize>(x: &[[f64; K]], m: &Mat<K>) -> Vec<[f64; K]> {
    x.iter().map(|x| row_mul(x, &m.a)).collect()
}

fn assert_close<const K: usize>(x: &[[f64; K]], y: &[[f64; K]], bound: f64) {
    let entries = x.as_flattened().iter().zip(y.as_flattened());
    entries.for_each(|(x, y)| assert!((x - y).abs() <= bound, "{x:e} against {y:e}"));
}

/// Runs a block until its estimates reach `1e-12`, its space ends or the recurrence refuses it, at
/// most `maxiter` steps, checking each step's bases and three-term relations and that `x` solves
/// every column to `solved·‖Â‖‖b‖`. Returns the width of `U₁` and the steps.
fn run_block<const K: usize>(
    op: &impl Operator,
    m: &DiagOp,
    b: &[[f64; K]],
    window: usize,
    maxiter: usize,
    solved: f64,
) -> (usize, usize) {
    let mut stream = ModifiedGolubKahan::<_, _, K>::new(op, m, window);
    stream.bufs.u.copy_from_slice(b);
    let mut step = stream.start_block(gram(b, None)).unwrap();
    let width = step.beta.r;
    let mut recurrence = Recurrence::start(&step);
    let mut solution = SolutionState::init(&stream.bufs.v);
    let orthonormal =
        |g: Square<K>, width| assert_close(&g, &Mat::<K>::diagonal(width, 1.0).a, 1e-7);
    let mut before: Option<([Vec<[f64; K]>; 3], Mat<K>)> = None;
    let mut steps = 0;
    loop {
        let (u, p) = (
            times(&stream.bufs.u, &stream.tu),
            times(&stream.bufs.p, &stream.right.t()),
        );
        let v = stream.bufs.v.clone();
        orthonormal(gram(&u, None), step.beta.r);
        orthonormal(gram(&v, Some(&p)), step.alpha.c);
        let of_u = times(&u, &step.beta);
        let mut of_p = times(&p, &step.alpha.t());
        match &before {
            None => {
                let largest = b
                    .as_flattened()
                    .iter()
                    .fold(0.0, |max: f64, b| max.max(b.abs()));
                assert_close(&of_u, b, 1e-14 * largest);
            }
            Some(([u0, v0, p0], alpha)) => {
                let mut left = applied(op, v0, false);
                zip_rows(&mut left, &times(u0, alpha), |x, y| {
                    std::array::from_fn(|j| x[j] - y[j])
                });
                assert_close(&left, &of_u, NEGLIGIBLE * step.norm);
                zip_rows(&mut of_p, &times(p0, &step.beta.t()), |x, y| {
                    std::array::from_fn(|j| x[j] + y[j])
                });
            }
        }
        // As large as a dropped direction may be.
        assert_close(&applied(op, &u, true), &of_p, NEGLIGIBLE * step.norm);
        if step.alpha.c == 0 || steps == maxiter {
            break;
        }
        before = Some(([u, v, p], step.alpha));
        step = stream.step_block().unwrap();
        let Ok(taken) = recurrence.step(&step) else {
            break;
        };
        steps += 1;
        solution.update(&stream.bufs.v, &taken);
        let mut columns = taken.normar.iter().zip(&taken.residual);
        if columns.all(|(normar, residual)| *normar <= 1e-12 * step.norm * residual) {
            break;
        }
    }
    let mut r = applied(op, solution.correction().as_chunks::<K>().0, false);
    zip_rows(&mut r, b, |ax, b| std::array::from_fn(|j| b[j] - ax[j]));
    let gradient = applied(op, &r, true);
    for j in 0..K {
        let backward = norms(&gradient)[j] / (step.norm * norms(b)[j]);
        assert!(backward <= solved, "column {j}: {backward:e} after {steps}");
    }
    (width, steps)
}

#[rstest]
fn a_block_solves_its_columns(#[values(0, 3)] window: usize) {
    fn check<const K: usize>(window: usize) {
        let op = dense(60, 20);
        let m = jacobi(&op);
        let (width, _) = run_block(&op, &m, &rhs::<K>(60), window, 60, 1e-11);
        assert_eq!(width, K);
    }
    check::<1>(window);
    check::<2>(window);
    check::<3>(window);
    check::<5>(window);
    check::<8>(window);
}

/// Of six columns three are combinations of the others, one of them `1e6` larger.
#[test]
fn dependent_right_hand_sides_share_their_directions() {
    let op = dense(60, 20);
    let b: Vec<[f64; 6]> = rhs::<3>(60)
        .iter()
        .map(|&[x, y, z]| [x, y, x, 2.0 * x - 3.0 * y, 1e6 * y - 0.5 * x, z])
        .collect();
    let (width, _) = run_block(&op, &jacobi(&op), &b, 0, 60, 1e-11);
    assert_eq!(width, 3);
}

/// Restarted from residuals this close, the block would never see what tells them apart.
#[test]
fn a_small_difference_between_right_hand_sides_counts() {
    let op = dense(60, 20);
    let b: Vec<[f64; 2]> = rhs::<2>(60)
        .iter()
        .map(|&[x, y]| [x, x + 1e-11 * y])
        .collect();
    let (width, _) = run_block(&op, &jacobi(&op), &b, 0, 60, 1e-11);
    assert_eq!(width, 2);
}

/// Five distinct singular values: the space ends after five steps, whatever its width.
#[test]
fn an_exhausted_space_ends() {
    let op = DiagOp((0..60).map(|i| 1.0 + (i % 5) as f64).collect());
    let (_, steps) = run_block(&op, &DiagOp(vec![1.0; 60]), &rhs::<4>(60), 0, 60, 1e-11);
    assert!(steps <= 6, "{steps} steps");
}

/// Two factors, the second projected out: the null space is the constants of each connected part.
/// Small and with a window, the space soon ends there, on rounding the recurrence must refuse: one
/// step more leaves backward errors of `1e5`.
fn reduced_pair(seed: usize) -> DenseOp {
    let draw = noise(100 + seed);
    let mut at = 0;
    let mut pick = |from: usize, to: usize| {
        at += 1;
        from + ((draw(at) + 1.0) / 2.0 * (to - from) as f64) as usize
    };
    let (cols, others, parts) = (pick(5, 35), pick(5, 35), pick(1, 4));
    let mut counts = vec![vec![0.0; cols]; others.next_multiple_of(parts)];
    for _ in 0..pick(1, 6) * (cols + others) {
        let i = pick(0, cols);
        counts[pick(0, others.div_ceil(parts)) * parts + i % parts][i] += 1.0;
    }
    let mut data = Vec::new();
    for counts in &counts {
        let total: f64 = counts.iter().sum();
        for i in (0..cols).filter(|&i| counts[i] > 0.0) {
            let entry = |k: usize| f64::from(u8::from(i == k)) - counts[k] / total;
            data.extend((0..cols).map(|k| counts[i].sqrt() * entry(k)));
        }
    }
    DenseOp {
        rows: data.len() / cols,
        cols,
        data,
    }
}

#[test]
fn a_null_space_stays_out_of_the_solution() {
    fn check<const K: usize>() {
        for seed in 0..50 {
            let op = reduced_pair(seed);
            run_block(&op, &jacobi(&op), &rhs::<K>(op.rows), 10, 100, 1e-6);
        }
    }
    check::<2>();
    check::<3>();
    check::<5>();
}

/// `β₂/α₁ = 2^1030` is not a double, while `β₂` times the normalized `P̃₁` is; `α₁α₂ = det A`.
#[test]
fn an_overflowing_ratio_keeps_the_next_direction() {
    let two = |e| ldexp(1.0, e);
    let op = DiagOp(vec![two(800), two(-400)]);
    let mut stream = ModifiedGolubKahan::<_, _, 1>::new(&op, &IdentityOp { n: 2 }, 0);
    stream.bufs.u = vec![[two(-1030)], [1.0]];
    let first = stream.start_block([[1.0]]).unwrap();
    let second = stream.step_block().unwrap();
    let (alpha, beta) = (
        |step: BidiagStep<1>| step.alpha.a[0][0],
        second.beta.a[0][0],
    );
    assert_eq!(
        (alpha(first), beta, alpha(second)),
        (two(-230), two(800), two(630))
    );
}

/// `β₂ = 2^-366` beside `α₁ = 2^500`: one column loses no direction, however small.
#[test]
fn one_column_keeps_a_direction_far_below_the_norm() {
    let two = |e: i32| 2f64.powi(e);
    let op = DenseOp {
        rows: 2,
        cols: 2,
        data: vec![two(500), 0.0, two(-366), 1.0],
    };
    let mut stream = ModifiedGolubKahan::<_, _, 1>::new(&op, &IdentityOp { n: 2 }, 0);
    stream.bufs.u = vec![[1.0], [0.0]];
    stream.start_block([[1.0]]).unwrap();
    assert_eq!(stream.step_block().unwrap().beta.a, [[two(-366)]]);
}

/// Every row twice: the second column, `(r, −r)`, is orthogonal to the range, its `Aᵀu` rounding.
#[test]
fn a_column_without_a_gradient_starts_no_direction() {
    let half = dense(30, 20);
    let op = DenseOp {
        rows: 60,
        cols: 20,
        data: half.data.repeat(2),
    };
    let sign = |i: usize| if i < 30 { 1.0 } else { -1.0 };
    let b = rhs::<2>(60);
    let mut stream = ModifiedGolubKahan::<_, _, 2>::new(&op, &IdentityOp { n: 20 }, 0);
    stream.bufs.u = (0..60).map(|i| [b[i][0], sign(i) * b[i % 30][1]]).collect();
    let g = gram(&stream.bufs.u, None);
    let step = stream.start_block(g).unwrap();
    assert_eq!((step.beta.r, step.alpha.c), (2, 1));
}
