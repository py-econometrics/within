//! Vector kernels the LSMR passes share: sums added in a tree fixed by the length, norms and
//! products that stay in the double range wherever their value does.

#[cfg(test)]
mod tests;

use super::finite;
use super::magnitude::{exponent, ldexp, Magnitude};
use crate::{MemStack, Operator, SolveError};
use inflight::parallel::{Blocks, Split, Threads};

/// Below this count the elementwise kernels run sequentially; rayon wake/steal would dominate.
const LSMR_PAR_THRESHOLD: usize = 10_000;
/// Per-worker chunk size: large enough to clear rayon dispatch, small enough to stay L1-resident.
pub(super) const LSMR_UPDATE_CHUNK: usize = 4096;

/// Every thread for an elementwise kernel over `len` entries past [`LSMR_PAR_THRESHOLD`], else the
/// calling thread.
fn update_threads(len: usize) -> Threads {
    match len >= LSMR_PAR_THRESHOLD {
        true => Threads::All,
        false => Threads::ONE,
    }
}

/// Independent accumulators per leaf: a single add chain is latency-bound and never vectorizes.
const LANES: usize = 8;

/// Below this count a sum runs on the calling thread: a fork costs more than a sequential sum.
const LSMR_SUM_PAR_THRESHOLD: usize = 1 << 16;

/// `Σ leaf` over `LSMR_UPDATE_CHUNK` pieces in a tree fixed by the length.
#[inline]
fn chunked_sum<P: Split>(input: P, leaf: impl Fn(P) -> f64 + Sync) -> f64 {
    let threads = match input.n_items() > LSMR_SUM_PAR_THRESHOLD {
        true => Threads::All,
        false => Threads::ONE,
    };
    let blocks = Blocks::new(input, LSMR_UPDATE_CHUNK);
    threads.fold_tree(blocks, |(_, piece)| leaf(piece), |a, b| a + b)
}

/// `y /= d` without over/underflow unless `y / d` does, to one rounding at `f64::MAX` (`drscl`).
#[inline]
pub(super) fn normalize(y: &mut [f64], d: f64) {
    if d > 0.0 {
        let inv = 1.0 / d;
        let seq = |c: &mut [f64]| {
            if inv.is_normal() {
                c.iter_mut().for_each(|yi| *yi *= inv);
            } else {
                c.iter_mut().for_each(|yi| *yi /= d);
            }
        };
        update_threads(y.len()).for_each_chunk(y, LSMR_UPDATE_CHUNK, |_, c| seq(c));
    }
}

/// Inner product of two vectors.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a_lanes, a_tail), (b_lanes, b_tail)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let tail: f64 = (a_tail.iter()).zip(b_tail).map(|(x, y)| x * y).sum();
    let mut acc = [0.0; LANES];
    for (x, y) in a_lanes.iter().zip(b_lanes) {
        for ((s, xi), yi) in acc.iter_mut().zip(x).zip(y) {
            *s += xi * yi;
        }
    }
    acc.iter().sum::<f64>() + tail
}

/// Dot product added in a tree fixed by the length alone.
#[inline]
fn par_dot(a: &[f64], b: &[f64]) -> f64 {
    chunked_sum((a, b), |(ac, bc)| dot(ac, bc))
}

/// Why [`alpha_from_vp`] refused a pair.
#[derive(Debug)]
pub(super) enum AlphaError {
    /// `⟨v, p̃⟩ < −√ε·‖v‖‖p̃‖`: an indefinite `M⁻¹`, or a `v` that drifted from `M⁻¹ p̃`. The
    /// threshold covers the dot product's own rounding, at most `γₙ |v|ᵀ|p̃| ≤ γₙ ‖v‖‖p̃‖` with
    /// `γₙ = nu/(1 − nu) ≈ nu` (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
    /// §3.1): `√ε ≈ 1.5e-8` admits it up to `n ≈ 1.3e8` terms in the worst case, and far more at
    /// the typical `√n·u`. The error of `v = M⁻¹p̃` itself, which the threshold also absorbs, is
    /// not bounded here: the tests bracket the threshold from both sides.
    NegativeMetric,
    Invalid(SolveError),
}

impl From<SolveError> for AlphaError {
    fn from(err: SolveError) -> Self {
        Self::Invalid(err)
    }
}

impl From<AlphaError> for SolveError {
    fn from(err: AlphaError) -> Self {
        match err {
            AlphaError::NegativeMetric => SolveError::InvalidInput {
                context: "mlsmr",
                message: "preconditioner indefinite (⟨p̃, M⁻¹p̃⟩ < 0)".to_string(),
            },
            AlphaError::Invalid(err) => err,
        }
    }
}

/// `α = √⟨v, p̃⟩`; a `vp` negative within `√ε·‖v‖‖p̃‖` clamps to 0, an indefinite `M⁻¹` raises.
pub(super) fn alpha_from_vp(v: &[f64], p_tilde: &[f64]) -> Result<f64, AlphaError> {
    // A NaN `vp` may be `∞ − ∞` from finite vectors; the norms below reject a NaN entry.
    let vp = par_dot(v, p_tilde);
    if vp.is_normal() && vp > 0.0 {
        return Ok(vp.sqrt());
    }
    // `vp` is a product of two norms, so it vanishes and overflows at magnitudes α itself holds.
    let norm_v = finite(super::vec_norm(v), "‖v‖")?;
    let norm_p = finite(super::vec_norm(p_tilde), "‖p̃‖")?;
    if norm_v == 0.0 || norm_p == 0.0 {
        return Ok(0.0);
    }
    // Even shifts to near `2^500` keep the re-sum below `2^1003` and let `√` halve the total exactly.
    let shift = |norm: f64| (500 - exponent(norm)) & !1;
    let (kv, kp) = (shift(norm_v), shift(norm_p));
    let scaled: f64 = v
        .iter()
        .zip(p_tilde)
        .map(|(&x, &y)| ldexp(x, kv) * ldexp(y, kp))
        .sum();
    if scaled < -f64::EPSILON.sqrt() * ldexp(norm_v, kv) * ldexp(norm_p, kp) {
        return Err(AlphaError::NegativeMetric);
    }
    // A normal `vp` rounded fewer times than the re-sum; a subnormal or overflowed one did not.
    if vp < 0.0 && vp.is_normal() {
        return Ok(0.0);
    }
    Ok(ldexp(scaled.max(0.0).sqrt(), -(kv + kp) / 2))
}

/// `‖v‖` from an unscaled `‖v‖²`; an over/underflowed or subnormal sum pays the max-scaled pass.
fn norm_from_sq(v: &[f64], sq: f64) -> f64 {
    if sq.is_normal() {
        sq.sqrt()
    } else {
        super::vec_norm(v)
    }
}

pub(super) fn par_norm(v: &[f64]) -> f64 {
    norm_from_sq(v, par_dot(v, v))
}

/// `Aᵀ rhs = 2ᵏ·g` for the `g` that [`adjoint_image`] leaves.
#[derive(Clone, Copy)]
pub(super) struct AdjointImage {
    pub(super) k: i32,
    pub(super) g_norm: f64,
}

impl AdjointImage {
    /// `‖Aᵀ rhs‖`, which may not be a double.
    pub(super) fn norm(self) -> Magnitude {
        Magnitude::product(self.g_norm, ldexp(1.0, self.k))
    }
}

/// `Aᵀ` of `rhs`, or of `rhs·2⁻ᵏ` in `unit` where `‖rhs‖` is not normal, or where the raw image
/// overflows (`‖rhs‖ ≥ 2`) or is zero or subnormal (`‖rhs‖ < 1`). Without a `unit`, that rare
/// scaled apply takes a buffer of its own, so `rhs` stays as it was.
pub(super) fn adjoint_image<A: Operator + ?Sized>(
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
        let g_norm = par_norm(g);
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
    Ok(AdjointImage {
        k,
        g_norm: par_norm(g),
    })
}
