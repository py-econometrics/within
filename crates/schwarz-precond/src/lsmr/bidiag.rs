//! Golub–Kahan in the `M⁻¹` metric on blocks of `K` columns, feeding the LSMR recurrence.
//!
//! `B = U₁β₁`, `AᵀU_{k+1} − P̃_kβ_{k+1}ᵀ = P̃_{k+1}α_{k+1}ᵀ` with `V_k = M⁻¹P̃_k` and `V_kᵀP̃_k = I`, and
//! `A V_k − U_kα_k = U_{k+1}β_{k+1}`. A direction that vanishes is dropped, never divided by and
//! never replaced, so blocks shrink: a replacement would have to be orthogonal to every earlier
//! block, which a short recurrence cannot give.

#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::VecDeque;

use super::basis::{metric_norm, ortho, tolerance, Basis, Block};
use super::kernels::{
    cross, gram, interleave, norm, normalize, row_mul, turn, update, xpby_norm, zip_rows, Square,
};
use super::magnitude::{exponent, ldexp, Magnitude};
use super::mat::Mat;
use crate::{MemBuffer, MemStack, Operator, SolveError};

/// A right-hand side is dropped only where its remainder is as small as the rounding of the others. A
/// larger one counts: of two residuals that agree outside the range, where a solve leaves them, the
/// small part inside it is all that a restart is for.
const ROUNDING: f64 = 64.0 * f64::EPSILON;

/// What a basis' coefficients are, for an error.
const ALPHA: &str = "α, from an image of the adjoint or the preconditioner";
const BETA: &str = "β, from an image of the operator";

/// `u = rhs − A x`, returning `‖u‖`.
fn residual_into<A: Operator + ?Sized>(
    operator: &A,
    x: &[f64],
    rhs: &[f64],
    u: &mut [f64],
    stack: &mut MemStack,
) -> Result<f64, SolveError> {
    operator.apply_with(x.into(), (&mut *u).into(), stack)?;
    Ok(xpby_norm(rhs, -1.0, u))
}

/// The last blocks `(V_j, P̃_j)`: windowed MGS in the `M⁻¹` semi-inner product. With `V_j = M⁻¹P̃_j`,
/// the coefficient of `P̃_j` in `p̃` is `P̃_jᵀM⁻¹p̃ = P̃_jᵀv`, which needs no `M` and holds for a singular
/// `M⁻¹`.
struct Window<const K: usize> {
    blocks: VecDeque<[Vec<[f64; K]>; 2]>,
    cap: usize,
}

impl<const K: usize> Window<K> {
    /// `v ← v − V_j C`, `p ← p − P̃_j C` with `C = P̃_jᵀ v` for each block held, oldest first.
    fn reorthogonalize(&self, v: &mut [[f64; K]], p: &mut [[f64; K]]) {
        for [v_j, p_j] in &self.blocks {
            let c = cross(p_j, v);
            let less = |x: &[f64; K], y: &[f64; K]| {
                let d = row_mul(y, &c);
                std::array::from_fn(|j| x[j] - d[j])
            };
            zip_rows(v, v_j, less);
            zip_rows(p, p_j, less);
        }
    }

    /// Keeps `(v, p·t)`, in the oldest block's storage once `cap` are held.
    fn push(&mut self, v: &[[f64; K]], p: &[[f64; K]], t: &Square<K>) {
        if self.cap == 0 {
            return;
        }
        match self.blocks.len() < self.cap {
            true => self.blocks.push_back(Default::default()),
            false => self.blocks.rotate_left(1),
        }
        if let Some([kept_v, kept_p]) = self.blocks.back_mut() {
            v.clone_into(kept_v);
            kept_p.resize(p.len(), [0.0; K]);
            zip_rows(kept_p, p, |_, p| row_mul(p, t));
        }
    }
}

/// One step of the process, or its start, whose `β₁` are the coefficients of `B` in `U₁`.
#[derive(Clone, Copy)]
pub(super) struct BidiagStep<const K: usize> {
    pub(super) beta: Mat<K>,
    /// A column per direction of `V_{k+1}`.
    pub(super) alpha: Mat<K>,
    /// The `‖Â‖` estimate: the largest column norm of the bidiagonal matrix so far, a lower bound on
    /// `‖Â‖₂`, so the trigger cannot read a backward error smaller than the stream's own. Not the
    /// norm floor `ν`, which bounds `‖A‖₂` from below.
    pub(super) norm: f64,
}

impl<const K: usize> BidiagStep<K> {
    /// Of a start: the columns' `‖b‖`, and for columns `b` of norm 1 their coefficients in `U₁` and
    /// those of `Âᵀb` in `V₁`. A zero `b` stays zero.
    pub(super) fn normalized(&self) -> ([f64; K], Mat<K>, Mat<K>) {
        let (norms, beta) = (self.beta.norms(), &self.beta);
        let unit = Mat::new(beta.r, K, |i, j| match norms[j] {
            0.0 => 0.0,
            norm => beta.a[i][j] / norm,
        });
        (norms, unit, self.alpha.t().mul(&unit))
    }

    /// Of a start: the columns' `‖b‖` and `‖Âᵀb‖`, which may not be a double.
    pub(super) fn references(&self) -> [(f64, Magnitude); K] {
        let (norms, _, gradients) = self.normalized();
        let gradients = gradients.norms();
        std::array::from_fn(|j| (norms[j], Magnitude::product(gradients[j], norms[j])))
    }
}

/// `Aᵀ rhs = 2ᵏ·g` for the `g` that [`adjoint_image`] leaves.
#[derive(Clone, Copy)]
struct AdjointImage {
    k: i32,
    g_norm: f64,
}

impl AdjointImage {
    /// `‖Aᵀ rhs‖`, which may not be a double.
    fn norm(self) -> Magnitude {
        Magnitude::product(self.g_norm, ldexp(1.0, self.k))
    }
}

/// `Aᵀ` of `rhs`, or of `rhs·2⁻ᵏ` in `unit` where `‖rhs‖` is not normal, or where the raw image
/// overflows (`‖rhs‖ ≥ 2`) or is zero or subnormal (`‖rhs‖ < 1`). Without a `unit`, that rare
/// scaled apply takes a buffer of its own, so `rhs` stays as it was.
fn adjoint_image<A: Operator + ?Sized>(
    operator: &A,
    rhs: &[f64],
    rhs_norm: f64,
    unit: Option<&mut [f64]>,
    g: &mut [f64],
    stack: &mut MemStack,
) -> Result<AdjointImage, SolveError> {
    // Scaling first flushes the entries far below `‖rhs‖`, which `Aᵀ` may amplify back into range.
    let k = exponent(rhs_norm);
    if rhs_norm.is_normal() {
        operator.apply_adjoint_with(rhs.into(), (&mut *g).into(), stack)?;
        let g_norm = norm(g);
        // Scaled down, a finite image only loses digits: only an overflow needs it. Scaled up, a
        // non-finite image only overflows further, while a zero or subnormal one may be an
        // underflow; telling that from a true zero would take `A`'s smallest nonzero entries,
        // which `Operator` does not carry.
        if k == 0 || g_norm.is_normal() || (k > 0) == g_norm.is_finite() {
            return Ok(AdjointImage { k: 0, g_norm });
        }
    }
    let mut owned = Vec::new();
    let unit = unit.unwrap_or_else(|| {
        owned.resize(rhs.len(), 0.0);
        &mut owned
    });
    // A power of two scales exactly.
    unit.iter_mut()
        .zip(rhs)
        .for_each(|(u, &r)| *u = ldexp(r, -k));
    operator.apply_adjoint_with((&*unit).into(), (&mut *g).into(), stack)?;
    Ok(AdjointImage { k, g_norm: norm(g) })
}

/// Stream feeding LSMR its columns' `(α, β)` and the matching orthonormal `V_k`.
///
/// A stream that measures one column's true residual gives up the scratch holding it, so it is
/// [`Staged`] until a start or a resume hands the vector back: only a stream holding none can step.
pub(super) trait Bidiagonalization<const K: usize>: Sized {
    /// Advance one step. After the call, `v()` is the orthonormal `V_{k+1}`.
    fn step(&mut self) -> Result<BidiagStep<K>, SolveError>;
    /// Most recent orthonormal block.
    fn v(&self) -> &[[f64; K]];
    /// One column's `rhs − A x` and its norm, one `A` apply, on scratch the stream gives up while
    /// staged.
    fn stage(self, x: &[f64], rhs: &[f64]) -> Result<Staged<Self, K>, SolveError>;
    /// `‖Aᵀr‖` for the residual this stream staged, on scratch that spares it; [`Staged`] asks.
    fn unpreconditioned_gradient(
        &mut self,
        staged: &TrueResidual<K>,
    ) -> Result<Magnitude, SolveError>;
    /// The operator's [`norm_floor`](crate::Operator::norm_floor), `ν ≤ ‖A‖₂`, asked for once.
    fn norm_floor(&mut self) -> Result<f64, SolveError>;
    /// Take back the scratch the staged residual holds, to step on past it; [`Staged`] asks.
    fn resume(&mut self, staged: TrueResidual<K>);
}

/// A stream of one column, which can start over.
pub(super) trait Restart: Bidiagonalization<1> {
    /// Start a fresh sequence from the residual this stream staged, `β₁` its norm: the run's first
    /// start or a restart after a refuted audit; [`Staged`] asks.
    fn start(&mut self, staged: TrueResidual<1>) -> Result<BidiagStep<1>, SolveError>;
    /// After `α₁ = 0`, a gradient the metric hid: `‖Aᵀ rhs‖ / ‖rhs‖` and `‖Aᵀ b‖`, or none where
    /// `‖Aᵀ rhs‖` is measured exactly zero, which certifies the start.
    fn hidden_gradient(
        &mut self,
        b: &[f64],
        b_norm: f64,
    ) -> Result<Option<(f64, Magnitude)>, SolveError>;
}

/// `rhs − A x` and its norm, held together: [`stage`](Bidiagonalization::stage) measures both, and a
/// cold start holds `b` with the norm its caller measured.
pub(super) struct TrueResidual<const K: usize> {
    /// The residual is the first of its `K` columns' worth of entries, all in one piece.
    r: Vec<[f64; K]>,
    norm: f64,
}

impl<const K: usize> TrueResidual<K> {
    fn r(&self) -> &[f64] {
        &self.r.as_flattened()[..self.r.len()]
    }

    /// A residual of norm `norm` and no entries, for a stream that only scripts its measurements.
    #[cfg(test)]
    pub(super) fn scripted(norm: f64) -> Self {
        Self {
            r: Vec::new(),
            norm,
        }
    }
}

/// A stream holding a staged true residual. It cannot step; a start, a resume, or handing
/// the residual back spends it.
pub(super) struct Staged<B, const K: usize> {
    stream: B,
    residual: TrueResidual<K>,
}

impl<B: Bidiagonalization<K>, const K: usize> Staged<B, K> {
    /// `stream`, holding the `residual` it measured.
    pub(super) fn new(stream: B, residual: TrueResidual<K>) -> Self {
        Self { stream, residual }
    }

    /// `‖rhs − A x‖`.
    pub(super) fn norm(&self) -> f64 {
        self.residual.norm
    }

    /// The measured `‖Aᵀr‖`, one `Aᵀ` apply, and the operator's norm floor `ν ≤ ‖A‖₂`.
    pub(super) fn unpreconditioned_gradient(&mut self) -> Result<(Magnitude, f64), SolveError> {
        let gradient = self.stream.unpreconditioned_gradient(&self.residual)?;
        Ok((gradient, self.stream.norm_floor()?))
    }

    /// The stream, to step on past the staged residual.
    pub(super) fn resume(self) -> B {
        let mut stream = self.stream;
        stream.resume(self.residual);
        stream
    }

    /// The residual `rhs − A x`, and the stream for the others of several columns, where it takes the
    /// storage of the `rhs`; one column's stream gives its own.
    pub(super) fn into_residual(self, rhs: Cow<'_, [f64]>) -> (Vec<f64>, Option<B>) {
        match K {
            1 => (self.residual.r.into_flattened(), None),
            _ => {
                let mut r = rhs.into_owned();
                r.copy_from_slice(self.residual.r());
                (r, Some(self.resume()))
            }
        }
    }
}

impl<B: Restart> Staged<B, 1> {
    /// A fresh sequence started from the staged residual, at the run's start or a restart: the
    /// stream and its first step `(α₁, β₁)`.
    pub(super) fn start(self) -> Result<(B, BidiagStep<1>), SolveError> {
        let mut stream = self.stream;
        let step1 = stream.start(self.residual)?;
        Ok((stream, step1))
    }
}

impl<A: Operator + ?Sized, M: Operator + ?Sized, const K: usize> Bidiagonalization<K>
    for ModifiedGolubKahan<'_, A, M, K>
{
    fn step(&mut self) -> Result<BidiagStep<K>, SolveError> {
        self.step_block()
    }

    fn v(&self) -> &[[f64; K]] {
        &self.bufs.v
    }

    fn stage(mut self, x: &[f64], rhs: &[f64]) -> Result<Staged<Self, K>, SolveError> {
        let mut r = std::mem::take(&mut self.bufs.av);
        let stack = MemStack::new(&mut self.bufs.stack);
        let column = &mut r.as_flattened_mut()[..rhs.len()];
        let norm = residual_into(self.operator, x, rhs, column, stack)?;
        Ok(Staged::new(self, TrueResidual { r, norm }))
    }

    fn unpreconditioned_gradient(
        &mut self,
        staged: &TrueResidual<K>,
    ) -> Result<Magnitude, SolveError> {
        let bufs = &mut self.bufs;
        let n = bufs.atu.len();
        // The stream needs `u`, and the staged `r` must stay exact for `start` and `into_residual`.
        let image = adjoint_image(
            self.operator,
            staged.r(),
            staged.norm,
            None,
            &mut bufs.atu.as_flattened_mut()[..n],
            MemStack::new(&mut bufs.stack),
        )?;
        Ok(image.norm())
    }

    fn norm_floor(&mut self) -> Result<f64, SolveError> {
        match self.floor {
            Some(floor) => Ok(floor),
            None => Ok(*self.floor.insert(self.operator.norm_floor()?)),
        }
    }

    fn resume(&mut self, staged: TrueResidual<K>) {
        self.bufs.av = staged.r;
    }
}

impl<A: Operator + ?Sized, M: Operator + ?Sized> Restart for ModifiedGolubKahan<'_, A, M, 1> {
    fn start(&mut self, staged: TrueResidual<1>) -> Result<BidiagStep<1>, SolveError> {
        self.bufs.av = std::mem::replace(&mut self.bufs.u, staged.r);
        self.start_block([[staged.norm * staged.norm]])
    }

    fn hidden_gradient(
        &mut self,
        b: &[f64],
        b_norm: f64,
    ) -> Result<Option<(f64, Magnitude)>, SolveError> {
        // At `α₁ = 0` the stream holds `p̃ = Aᵀu` for the unit `u`, so `‖p̃‖ = ‖Aᵀ rhs‖ / ‖rhs‖`.
        let gradient_per_unit_residual = norm(self.bufs.p.as_flattened());
        if gradient_per_unit_residual == 0.0 {
            return Ok(None);
        }
        let bufs = &mut self.bufs;
        let stack = MemStack::new(&mut bufs.stack);
        let b_image = adjoint_image(
            self.operator,
            b,
            b_norm,
            Some(bufs.u.as_flattened_mut()),
            bufs.atu.as_flattened_mut(),
            stack,
        )?;
        Ok(Some((gradient_per_unit_residual, b_image.norm())))
    }
}

/// Workspaces used by [`ModifiedGolubKahan`].
struct ModifiedGolubKahanBuffers<const K: usize> {
    /// `U_k = u·tu`, a transform of `m` rows saved.
    u: Vec<[f64; K]>,
    /// `V_k`, orthonormal in the metric.
    v: Vec<[f64; K]>,
    /// `P̃_k = p·t`, for the `t` of `right`.
    p: Vec<[f64; K]>,
    /// Scratch for `A V` (`m` rows); empty while a [`TrueResidual`] holds it.
    av: Vec<[f64; K]>,
    /// Scratch for `Aᵀu`.
    atu: Vec<[f64; K]>,
    /// Windowed reorthogonalization; it holds no blocks where it is disabled.
    window: Window<K>,
    /// What one apply of the operator or the preconditioner takes; the run applies one at a time.
    stack: MemBuffer,
}

/// Norms of `u`'s columns left as they are; `‖Aᵀu‖ ≤ 1e64 ‖A‖` caps raw `‖A‖` at `1e244`.
const RAW_U_NORMS: std::ops::RangeInclusive<f64> = 1e-64..=1e64;

/// Modified Golub-Kahan with `M ≈ AᵀA`, storing `P̃` untransformed so a step costs one `M⁻¹`.
pub(super) struct ModifiedGolubKahan<'a, A: Operator + ?Sized, M: Operator + ?Sized, const K: usize>
{
    operator: &'a A,
    preconditioner: &'a M,
    bufs: ModifiedGolubKahanBuffers<K>,
    tu: Mat<K>,
    /// Its coefficients are `α_kᵀ`.
    right: Basis<K>,
    /// As [`BidiagStep::norm`].
    norm: f64,
    /// The operator's norm floor, kept across restarts once an audit asked for it.
    floor: Option<f64>,
}

/// A start vector staged before its first step, which is all it offers besides its norm and
/// the start's metric reference: a stream without its first step cannot be stepped.
pub(super) struct StagedStart<'a, A: Operator + ?Sized, M: Operator + ?Sized>(
    Staged<ModifiedGolubKahan<'a, A, M, 1>, 1>,
);

impl<'a, A: Operator + ?Sized, M: Operator + ?Sized> StagedStart<'a, A, M> {
    /// `x₀ = 0`: `b` staged with `b_norm`, its norm as the caller measured it.
    pub(super) fn cold(
        operator: &'a A,
        preconditioner: &'a M,
        b: &[f64],
        b_norm: f64,
        local_size: usize,
    ) -> Self {
        let mut stream = ModifiedGolubKahan::new(operator, preconditioner, local_size);
        let mut r = std::mem::take(&mut stream.bufs.av);
        r.copy_from_slice(b.as_chunks().0);
        Self(Staged::new(stream, TrueResidual { r, norm: b_norm }))
    }

    /// `b − A x₀` staged, the way a refuted stop restarts.
    pub(super) fn warm(
        operator: &'a A,
        preconditioner: &'a M,
        x0: &[f64],
        b: &[f64],
        local_size: usize,
    ) -> Result<Self, SolveError> {
        let stream = ModifiedGolubKahan::new(operator, preconditioner, local_size);
        Ok(Self(stream.stage(x0, b)?))
    }

    /// The staged start's norm: `‖b‖` cold, the measured `‖b − A x₀‖` warm.
    pub(super) fn norm(&self) -> f64 {
        self.0.norm()
    }

    /// The run's first sequence, begun from the staged vector with `β₁` its norm: the stream and its
    /// first step `(α₁, β₁)`.
    pub(super) fn start(
        self,
    ) -> Result<(ModifiedGolubKahan<'a, A, M, 1>, BidiagStep<1>), SolveError> {
        self.0.start()
    }

    /// [`ModifiedGolubKahan::metric_reference`], on scratch that spares the staged start.
    pub(super) fn metric_reference(
        &mut self,
        rhs: &[f64],
        rhs_norm: f64,
    ) -> Result<Magnitude, SolveError> {
        self.0.stream.metric_reference(rhs, rhs_norm)
    }
}

impl<'a, A: Operator + ?Sized, M: Operator + ?Sized, const K: usize>
    ModifiedGolubKahan<'a, A, M, K>
{
    pub(super) fn new(operator: &'a A, preconditioner: &'a M, local_size: usize) -> Self {
        let (m, n) = (operator.nrows(), operator.ncols());
        let rows = |n: usize| vec![[0.0; K]; n];
        // An apply of the block, or an audit's of one column.
        let scratch = |k: usize| operator.scratch(k).or(preconditioner.scratch(k));
        Self {
            operator,
            preconditioner,
            bufs: ModifiedGolubKahanBuffers {
                stack: MemBuffer::new(scratch(K).or(scratch(1))),
                u: rows(m),
                v: rows(n),
                p: rows(n),
                av: rows(m),
                atu: rows(n),
                window: Window {
                    blocks: VecDeque::new(),
                    cap: local_size.min(m.min(n)),
                },
            },
            tu: Mat::zeros(0, 0),
            right: Basis::empty(),
            norm: 0.0,
            floor: None,
        }
    }

    /// The process on the columns `b − A x₀`, zero for an `x₀` there is none of.
    pub(super) fn start_columns(
        &mut self,
        b: [&[f64]; K],
        x0: [Option<&[f64]>; K],
    ) -> Result<BidiagStep<K>, SolveError> {
        let bufs = &mut self.bufs;
        interleave(&mut bufs.u, b.map(Some));
        if x0.iter().any(Option::is_some) {
            interleave(&mut bufs.v, x0);
            let stack = MemStack::new(&mut bufs.stack);
            (self.operator).apply_with((&bufs.v[..]).into(), (&mut bufs.av[..]).into(), stack)?;
            zip_rows(&mut bufs.u, &bufs.av, |b, ax| {
                std::array::from_fn(|j| b[j] - ax[j])
            });
        }
        let g = gram(&bufs.u, None);
        self.start_block(g)
    }

    /// `‖Âᵀ rhs‖ = ‖Aᵀ rhs‖·√(ĝᵀM⁻¹ĝ)` for unit `ĝ ∥ Aᵀ rhs`, on the scratch of a stream not
    /// started yet.
    pub(super) fn metric_reference(
        &mut self,
        rhs: &[f64],
        rhs_norm: f64,
    ) -> Result<Magnitude, SolveError> {
        let bufs = &mut self.bufs;
        let (m, n) = (bufs.u.len(), bufs.v.len());
        let g = &mut bufs.atu.as_flattened_mut()[..n];
        let mv = &mut bufs.v.as_flattened_mut()[..n];
        let stack = MemStack::new(&mut bufs.stack);
        let image = adjoint_image(
            self.operator,
            rhs,
            rhs_norm,
            Some(&mut bufs.u.as_flattened_mut()[..m]),
            g,
            stack,
        )?;
        if !image.g_norm.is_finite() {
            return Ok(Magnitude::from(image.g_norm));
        }
        // `gᵀM⁻¹g` overflows past `‖g‖ ≈ 1e154`, but `M⁻¹` of a subnormal `g` made unit may too.
        let scale = if image.g_norm.is_normal() {
            image.g_norm
        } else {
            1.0
        };
        normalize(g, scale);
        let (g, mv) = (g.as_chunks_mut().0, mv.as_chunks_mut().0);
        let mut apply = |g: &[[f64; 1]], mv: &mut [[f64; 1]]| {
            let stack = MemStack::new(&mut bufs.stack);
            (self.preconditioner).apply_with(g.into(), mv.into(), stack)
        };
        apply(g, mv)?;
        let alpha = metric_norm(Block::new(mv, Some((g, &mut apply)), ALPHA))?;
        Ok(Magnitude::product(ldexp(1.0, image.k), scale) * Magnitude::from(alpha))
    }

    /// `U₁β₁ = B` for the `B` in `u`, whose Gram matrix is `g`, and `V₁`.
    fn start_block(&mut self, g: Square<K>) -> Result<BidiagStep<K>, SolveError> {
        let u = &mut self.bufs.u;
        let basis = ortho(Block::new(u, None, BETA), K, g, None, ROUNDING)?;
        turn(u, &basis.t().a);
        let beta = basis.coeff;
        (self.tu, self.norm) = (Mat::diagonal(beta.r, 1.0), 0.0);
        self.bufs.window.blocks.clear();
        self.apply_adjoint()?;
        std::mem::swap(&mut self.bufs.p, &mut self.bufs.atu);
        self.next_v(beta)
    }

    /// `U_{k+1}β_{k+1} = A V_k − U_kα_k` and `P̃_{k+1}α_{k+1}ᵀ = AᵀU_{k+1} − P̃_kβ_{k+1}ᵀ`.
    fn step_block(&mut self) -> Result<BidiagStep<K>, SolveError> {
        let bufs = &mut self.bufs;
        let stack = MemStack::new(&mut bufs.stack);
        (self.operator).apply_with((&bufs.v[..]).into(), (&mut bufs.av[..]).into(), stack)?;
        let alpha = self.right.coeff.t();
        let minus = self.tu.mul(&alpha).a.map(|row| row.map(|a| -a));
        let g = update(&mut bufs.av, 1.0, &bufs.u, &minus);
        let image = Block::new(&mut bufs.av, None, BETA);
        let left = ortho(image, alpha.c, g, Some(self.norm), tolerance(alpha.c))?;
        std::mem::swap(&mut bufs.u, &mut bufs.av);
        let beta = left.coeff;
        self.tu = left.t();
        self.observe(alpha.over(&beta).norms());
        if beta.r == 0 {
            self.right = Basis::empty();
            return Ok(self.at(beta));
        }
        self.apply_adjoint()?;
        let mut carried = self.right.t_mul(&beta.t());
        let norms = carried.norms();
        if !norms[..beta.r].iter().all(|norm| norm.is_normal()) {
            // `t·βᵀ` can leave the range while `P̃_k`, whose `M⁻¹` image is `V_k`, does not.
            turn(&mut self.bufs.p, &self.right.t().a);
            carried = beta.t();
        }
        let (tu, bufs) = (&self.tu.a, &mut self.bufs);
        zip_rows(&mut bufs.p, &bufs.atu, |p, atu| {
            let (p, atu) = (row_mul(p, &carried.a), row_mul(atu, tu));
            std::array::from_fn(|j| atu[j] - p[j])
        });
        self.next_v(beta)
    }

    /// `atu ← Aᵀu`, which scales with `‖A‖‖u‖`: only a `‖u‖` far from 1 carries it off `P̃`'s scale.
    fn apply_adjoint(&mut self) -> Result<(), SolveError> {
        let bufs = &mut self.bufs;
        let (width, norms) = (self.tu.c, self.tu.norms());
        if !norms[..width].iter().all(|n| RAW_U_NORMS.contains(n)) {
            turn(&mut bufs.u, &self.tu.a);
            self.tu = Mat::diagonal(width, 1.0);
        }
        let stack = MemStack::new(&mut bufs.stack);
        (self.operator).apply_adjoint_with((&bufs.u[..]).into(), (&mut bufs.atu[..]).into(), stack)
    }

    /// `V_{k+1}` and `α_{k+1}` from the `P̃_{k+1}α_{k+1}ᵀ` in `p`.
    fn next_v(&mut self, beta: Mat<K>) -> Result<BidiagStep<K>, SolveError> {
        let ModifiedGolubKahanBuffers {
            v,
            p,
            window,
            stack,
            ..
        } = &mut self.bufs;
        let mut image = |p: &[[f64; K]], v: &mut [[f64; K]]| {
            (self.preconditioner).apply_with(p.into(), v.into(), MemStack::new(stack))
        };
        image(p, v)?;
        window.reorthogonalize(v, p);
        let g = gram(v, Some(p));
        let block = Block::new(v, Some((p, &mut image)), ALPHA);
        self.right = ortho(block, beta.r, g, Some(self.norm), tolerance(beta.r))?;
        let t = self.right.t();
        turn(v, &t.a);
        window.push(v, p, &t.a);
        Ok(self.at(beta))
    }

    fn observe(&mut self, norms: [f64; K]) {
        self.norm = norms.into_iter().fold(self.norm, f64::max);
    }

    fn at(&mut self, beta: Mat<K>) -> BidiagStep<K> {
        let alpha = self.right.coeff.t();
        self.observe(alpha.norms());
        let norm = self.norm;
        BidiagStep { beta, alpha, norm }
    }
}
