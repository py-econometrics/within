//! The prolongation `Rᵀ = [R₁ᵀ … Rₖᵀ]` of the stacked restriction, summing in a fixed order.

use inflight::parallel::Threads;

use crate::PackMut;

/// For each DOF, the slots of the stacked local vector holding it, in ascending slot order.
pub(crate) struct Prolongation {
    offsets: Vec<usize>,
    slots: Vec<u32>,
}

impl Prolongation {
    /// `dofs` yields each slot's DOF in slot order; it is walked twice, so it must clone cheaply.
    pub(crate) fn new(dofs: impl Iterator<Item = u32> + Clone, n_dofs: usize) -> Self {
        let mut offsets = vec![0usize; n_dofs + 1];
        for g in dofs.clone() {
            offsets[g as usize + 1] += 1;
        }
        for g in 0..n_dofs {
            offsets[g + 1] += offsets[g];
        }
        let mut next = offsets[..n_dofs].to_vec();
        let mut slots = vec![0u32; offsets[n_dofs]];
        for (s, g) in dofs.enumerate() {
            let at = &mut next[g as usize];
            slots[*at] = u32::try_from(s).expect("at most u32::MAX slots");
            *at += 1;
        }
        Self { offsets, slots }
    }

    pub(crate) fn n_dofs(&self) -> usize {
        self.offsets.len() - 1
    }

    /// `global[g] = Σ local[s]` over the slots `s` of `g`, summed in ascending `s`, in `global`'s
    /// columns `first..first + K`.
    pub(crate) fn apply<const K: usize>(&self, local: &[[f64; K]], global: PackMut, first: usize) {
        debug_assert_eq!(local.len(), self.slots.len());
        debug_assert_eq!(global.rows() + 1, self.offsets.len());
        const CHUNK: usize = 4096;
        let width = global.width();
        let grain = CHUNK.saturating_mul(width);
        Threads::All.for_each_chunk(global.into_flat(), grain, |at, chunk| {
            for (g, row) in (at / width..).zip(chunk.chunks_exact_mut(width)) {
                let mut sum = [0.0; K];
                for &s in &self.slots[self.offsets[g]..self.offsets[g + 1]] {
                    let row = sum.iter_mut().zip(&local[s as usize]);
                    row.for_each(|(sum, x)| *sum += x);
                }
                row[first..first + K].copy_from_slice(&sum);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inflight::parallel::testing::assert_pool_independent;
    use rstest::{fixture, rstest};

    #[test]
    fn sums_each_dof_in_slot_order() {
        let big = 2f64.powi(53);
        let p = Prolongation::new([1u32, 0, 1, 1].into_iter(), 3);
        let mut out = [f64::NAN; 3];
        p.apply(
            &[1.0, 3.0, big, -big].map(|x| [x]),
            (&mut out[..]).into(),
            0,
        );
        // `1 + 2⁵³` rounds to `2⁵³`; summed in reverse, DOF 1 would be 1.
        assert_eq!(out, [3.0, 0.0, 0.0]);
    }

    const SLOTS: u64 = 400_000;
    const DOFS: u64 = 50_000;

    /// Eight slots per DOF on average, hashed so each DOF's slots lie far apart.
    #[fixture]
    fn scattered_prolongation() -> Prolongation {
        let dofs = (0..SLOTS).map(|s| ((s * 2_654_435_761) % DOFS) as u32);
        Prolongation::new(dofs, DOFS as usize)
    }

    /// Entries spanning 30 decades, so a reordered sum rounds differently.
    #[fixture]
    fn wide_range_local() -> Vec<[f64; 1]> {
        (0..SLOTS as usize)
            .map(|i| [((i * 7919) % 997) as f64 * 10f64.powi((i % 31) as i32 - 15)])
            .collect()
    }

    #[rstest]
    fn the_result_does_not_depend_on_the_pool(
        scattered_prolongation: Prolongation,
        wide_range_local: Vec<[f64; 1]>,
    ) {
        assert_pool_independent(|| {
            // Into the middle one of three columns.
            let mut global = vec![0.0; 3 * DOFS as usize];
            scattered_prolongation.apply(&wide_range_local, PackMut::new(&mut global, 3), 1);
            global.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        });
    }
}
