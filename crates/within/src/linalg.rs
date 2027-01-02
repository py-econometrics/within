//! Shared dense linear-algebra kernels.

use schwarz_precond::MemStack;
use serde::{Deserialize, Serialize};

pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virtual = s - a;
    (s, (a - (s - b_virtual)) + (b - b_virtual))
}

/// Ogita–Rump–Oishi's Sum2: `hi + lo` is the sum, `lo` what `hi`'s rounded adds lost.
///
/// Prop. 4.5 (SISC 26(6), 2005) bounds one cascade of [`Self::add`] steps; its proof holds for the
/// tree the leaves and [`Self::merge`]s make. The sum plus every TwoSum error is exact (4.2). An
/// error is at most `u` times its TwoSum's sum (3.2), a float sum of the terms below it, so at
/// most `u(1 + γₙ₋₁)` times their magnitudes (2.4). A term lies below at most `n − 1` steps, so the
/// errors total at most `γₙ₋₁ Σ|x|`, (4.4) for a tree; the `lo`s sum them in any order within
/// `γₙ₋₂` of that (2.4), and (4.12) finishes: `n` terms land within `u|Σx| + γ²ₙ₋₁ Σ|x|`.
/// approx-chol's `Sum2` makes the same argument for its lanes. Error terms written to `lo`
/// directly are outside it.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sum2 {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

impl Sum2 {
    pub(crate) fn add(&mut self, x: f64) {
        let (hi, err) = two_sum(self.hi, x);
        self.hi = hi;
        self.lo += err;
    }

    pub(crate) fn add_product(&mut self, a: f64, b: f64) {
        let p = a * b;
        self.add(p);
        self.lo += a.mul_add(b, -p);
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.add(other.hi);
        self.lo += other.lo;
    }
}

pub(crate) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(&x, &y)| x * y).sum()
}

/// Square blocks: block `b` is the next `widths[b]` of `slots` and the next `widths[b]²` of `values`,
/// row-major. [`push`](Self::push) holds that shape, for the build and for decoded bytes alike.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(try_from = "DenseBlocksWire")]
pub(crate) struct DenseBlocks {
    widths: Vec<u32>,
    slots: Vec<u32>,
    values: Vec<f64>,
    /// The widest block, and the end of the slots.
    #[serde(skip)]
    pub(crate) widest: usize,
    #[serde(skip)]
    pub(crate) end: usize,
}

#[derive(Deserialize)]
struct DenseBlocksWire {
    widths: Vec<u32>,
    slots: Vec<u32>,
    values: Vec<f64>,
}

impl TryFrom<DenseBlocksWire> for DenseBlocks {
    type Error = &'static str;

    fn try_from(wire: DenseBlocksWire) -> Result<Self, Self::Error> {
        let (mut slots, mut values) = (&wire.slots[..], &wire.values[..]);
        // Blocks that share one would not commute, and their product not be symmetric.
        let mut sorted = slots.to_vec();
        sorted.sort_unstable();
        if !sorted.is_sorted_by(|a, b| a < b) {
            return Err("a slot is one block's");
        }
        let mut blocks = Self::default();
        for k in wire.widths.into_iter().map(|k| k as usize) {
            let on = slots.split_off(..k).ok_or("a block has k slots")?;
            let kk = k.checked_mul(k).ok_or("a block's size overflows")?;
            let block = values.split_off(..kk).ok_or("a block has k² values")?;
            blocks.push(on, block)?;
        }
        match (slots, values) {
            ([], []) => Ok(blocks),
            _ => Err("each slot and value is a block's"),
        }
    }
}

impl DenseBlocks {
    /// Appends a block on `slots`, its `values` row-major; refuses one without a slot, or of another shape.
    pub(crate) fn push(&mut self, slots: &[u32], values: &[f64]) -> Result<(), &'static str> {
        let k = slots.len();
        if k == 0 || values.len() != k * k {
            return Err("a block is k × k values, k at least 1");
        }
        self.slots.extend_from_slice(slots);
        self.values.extend_from_slice(values);
        let ends = slots.iter().map(|&slot| (slot as usize).saturating_add(1));
        self.end = ends.fold(self.end, usize::max);
        self.widths.push(k as u32);
        self.widest = self.widest.max(k);
        Ok(())
    }

    /// Each block's slots and values.
    pub(crate) fn blocks(&self) -> impl Iterator<Item = (&[u32], &[f64])> {
        let (mut slots, mut values) = (&self.slots[..], &self.values[..]);
        self.widths.iter().map(move |&k| {
            let k = k as usize;
            let on = slots.split_off(..k).expect("a block has k slots");
            (
                on,
                values.split_off(..k * k).expect("a block has k² values"),
            )
        })
    }

    /// `x ← B x` on `K` columns for each block `B`, or `x ← Bᵀ x`, a block at a time through `stack`.
    pub(crate) fn apply<const K: usize>(
        &self,
        transposed: bool,
        x: &mut [[f64; K]],
        stack: &mut MemStack,
    ) {
        for (slots, block) in self.blocks() {
            let k = slots.len();
            let (y, _) = stack.collect(slots.iter().map(|&slot| x[slot as usize]));
            for (at, &slot) in slots.iter().enumerate() {
                let (start, step) = if transposed { (at, k) } else { (at * k, 1) };
                let entries = block[start..].iter().step_by(step);
                // From -0.0, the additive identity, as a sum of floats starts.
                x[slot as usize] = (entries.zip(&*y)).fold([-0.0; K], |sum, (a, y)| {
                    std::array::from_fn(|c| sum[c] + a * y[c])
                });
            }
        }
    }
}

/// Rank tolerance, on the share of its norm a column has left: one below it drops, and two this close
/// are equal.
const RANK_TOL: f64 = 1e-5;

/// Orthonormalizes `v×v` Gramians; reused, a sweep over Gramians allocates nothing.
pub(crate) struct GramBasisWorkspace {
    /// Per column the rounding in its variance: a residual below that drops it too. 0 unless set.
    pub(crate) noise: Vec<f64>,
    gram: Vec<f64>,
    residual: Vec<f64>,
    q: Vec<f64>,
    rows: Vec<f64>,
    kept: Vec<bool>,
}

/// Which of the columns left becomes the next pivot.
#[derive(Clone, Copy)]
pub(crate) enum PivotOrder {
    /// The one with the largest share of its norm left, which reveals the rank.
    Largest,
    /// The first, for columns orthonormal but for rounding.
    Given,
}

/// Rows `W` in pivot order (row-major `rank × v`, `W·G·Wᵀ = I`); a dropped column is zero in `W`.
/// Row `k` is nonzero only at the first `k + 1` pivots, and is so at its own.
pub(crate) struct GramBasis<'a> {
    pub(crate) rows: &'a [f64],
    pub(crate) kept: &'a [bool],
}

impl GramBasisWorkspace {
    pub(crate) fn new(v: usize) -> Self {
        Self {
            noise: vec![0.0; v],
            gram: vec![0.0; v * v],
            residual: vec![0.0; v],
            q: vec![0.0; v],
            rows: Vec::with_capacity(v * v),
            kept: vec![false; v],
        }
    }

    /// Orthonormalize the row-major Gramian `fill` writes, by Gram–Schmidt with pivots in `order`.
    pub(crate) fn orthonormalize(
        &mut self,
        order: PivotOrder,
        fill: impl FnOnce(&mut [f64]),
    ) -> GramBasis<'_> {
        let Self {
            noise,
            gram,
            residual,
            q,
            rows,
            kept,
        } = self;
        let v = kept.len();
        fill(gram);
        for (r, j) in residual.iter_mut().zip(0..v) {
            *r = gram[j * v + j];
        }
        kept.fill(false);
        rows.clear();
        loop {
            // By share, a column that depends on the pivots is left with rounding of its own norm, which
            // the tolerance drops whatever the units. Of equal shares the largest column's: the shares
            // of two columns differ by at most the distance of their directions, so where one would
            // drop beside the other they are equal, and rounding hardly ever chooses.
            let variance = |j: usize| gram[j * v + j];
            let share = |j: usize| (residual[j] / variance(j)).sqrt();
            let mut left =
                (0..v).filter(|&j| !kept[j] && share(j) > RANK_TOL && residual[j] > noise[j]);
            let pivot = match order {
                PivotOrder::Largest => {
                    let most = left.clone().map(share).fold(0.0, f64::max);
                    left.filter(|&j| most - share(j) <= RANK_TOL)
                        .max_by(|&a, &b| variance(a).total_cmp(&variance(b)))
                }
                PivotOrder::Given => left.next(),
            };
            let Some(p) = pivot else { break };
            kept[p] = true;

            // q = (e_p − Σₜ ⟨e_p, qₜ⟩·qₜ)/√residual[p], each term divided first: ⟨e_p, qₜ⟩·qₜ can
            // overflow where the quotient does not.
            let norm = residual[p].sqrt();
            q.fill(0.0);
            q[p] = 1.0 / norm;
            for q_t in rows.chunks_exact(v) {
                let c = dot(&gram[p * v..][..v], q_t) / norm;
                for (qj, &qtj) in q.iter_mut().zip(q_t) {
                    *qj -= c * qtj;
                }
            }

            // Pythagoras: projecting out q costs every column ⟨e_j, q⟩² of variance.
            for (r, g_row) in residual.iter_mut().zip(gram.chunks_exact(v)) {
                let c = dot(g_row, q);
                *r -= c * c;
            }
            rows.extend_from_slice(q);
        }
        GramBasis { rows, kept }
    }
}

#[cfg(test)]
mod tests {
    use schwarz_precond::{MemBuffer, StackReq};

    use super::*;

    /// Blocks decode only in their shape: `k` slots and `k²` values each, `k` at least 1.
    #[test]
    fn malformed_blocks_do_not_decode() {
        let decode = |widths: &[u32], slots: &[u32], n_values: usize| {
            let bytes = postcard::to_stdvec(&(widths, slots, vec![0.0; n_values]));
            postcard::from_bytes::<DenseBlocks>(&bytes.expect("serialize"))
        };
        for (widths, slots, n_values) in [
            (&[0][..], &[][..], 0),
            (&[2], &[0], 1),
            (&[2], &[0, 1], 3),
            (&[1], &[0], 2),
            (&[1], &[0, 1], 1),
            (&[1, 1], &[0, 0], 2),
            (&[u32::MAX], &[0], 1),
        ] {
            assert!(decode(widths, slots, n_values).is_err(), "{widths:?}");
        }
        let blocks = decode(&[1, 2], &[3, 0, 1], 5).expect("a 1×1 and a 2×2 block decode");
        assert_eq!((blocks.end, blocks.widest), (4, 2));
    }

    #[test]
    fn blocks_apply_on_their_slots() {
        let mut blocks = DenseBlocks::default();
        (blocks.push(&[2, 0], &[1.0, 2.0, 0.0, 3.0])).expect("a 2×2 block");
        blocks.push(&[1], &[0.5]).expect("a 1×1 block");
        let mut buffer = MemBuffer::new(StackReq::new::<f64>(2 * blocks.widest));
        for (transposed, expected) in [
            (false, [[3.0, 30.0], [1.0, 10.0], [5.0, 50.0]]),
            (true, [[9.0, 90.0], [1.0, 10.0], [3.0, 30.0]]),
        ] {
            let mut x = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]];
            blocks.apply(transposed, &mut x, MemStack::new(&mut buffer));
            assert_eq!(x, expected);
        }
    }

    #[test]
    fn orthonormalizes_under_a_non_monotonic_pivot_order() {
        // The pivot sequence is 1 → 0 → 2: diagonal 5, then 0.95 and 0.86 of the norms left.
        let g = [2.0, 1.0, 0.5, 1.0, 5.0, 2.0, 0.5, 2.0, 3.0];
        let mut workspace = GramBasisWorkspace::new(3);
        let GramBasis { rows: w, kept } =
            workspace.orthonormalize(PivotOrder::Largest, |gram| gram.copy_from_slice(&g));
        assert_eq!(kept, [true; 3]);
        assert_eq!(w.len(), 9);

        for r in 0..3 {
            for s in 0..3 {
                let wgw: f64 = (0..3)
                    .flat_map(|j| (0..3).map(move |k| (j, k)))
                    .map(|(j, k)| w[r * 3 + j] * g[j * 3 + k] * w[s * 3 + k])
                    .sum();
                let expected = if r == s { 1.0 } else { 0.0 };
                assert!(
                    (wgw - expected).abs() < 1e-12,
                    "(W·G·Wᵀ)[{r}][{s}] = {wgw}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn a_dropped_column_is_zero_in_every_row() {
        // Both [1, 0] and [½, ½] satisfy W·G·Wᵀ = 1 here; only zero on the dropped column is valid.
        let g = [1.0, 1.0, 1.0, 1.0];
        let mut workspace = GramBasisWorkspace::new(2);
        let GramBasis { rows: w, kept } =
            workspace.orthonormalize(PivotOrder::Largest, |gram| gram.copy_from_slice(&g));
        assert_eq!(kept.iter().filter(|&&k| k).count(), 1);
        for (j, _) in kept.iter().enumerate().filter(|(_, &k)| !k) {
            assert!(w.as_chunks::<2>().0.iter().all(|row| row[j] == 0.0));
        }
    }
}
