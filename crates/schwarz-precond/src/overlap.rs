//! How the subdomains overlap: the weighted restrictions `D̃ᵢ Rᵢ`, and the prolongation `Σ Rᵢᵀ D̃ᵢ`
//! that sums in a fixed order.

use inflight::parallel::{Chunks, Threads};

use crate::error::BuildError;
use crate::{Pack, PackMut};

/// For each DOF, the slots of the stacked local vector holding it, in ascending slot order.
pub(crate) struct Overlap {
    offsets: Vec<usize>,
    slots: Vec<u32>,
    /// Two-sided partition of unity `Σ Rᵢᵀ D̃ᵢ² Rᵢ = I`: `1/√c` for a DOF in `c` subdomains.
    weights: Vec<f64>,
}

/// The weight of each of `n_dofs` DOFs on both sides of the local solves: `1/√c` in `c` of
/// `subdomains`, each given by its DOFs, and infinite in none. Panics on a DOF not below `n_dofs`.
pub fn overlap_weights<'a>(subdomains: impl Iterator<Item = &'a [u32]>, n_dofs: usize) -> Vec<f64> {
    let mut counts = vec![0u32; n_dofs];
    for &dof in subdomains.flatten() {
        counts[dof as usize] += 1;
    }
    let weight = |c: u32| 1.0 / f64::from(c).sqrt();
    counts.into_iter().map(weight).collect()
}

impl Overlap {
    /// `subdomains` yields each one's DOFs, whose slots follow each other in that order.
    pub(crate) fn new<'a>(
        subdomains: impl Iterator<Item = &'a [u32]> + Clone,
        n_dofs: usize,
    ) -> Result<Self, BuildError> {
        // The last DOF's index must fit `u32`, and the weights, the widest array, the address
        // space, which is the tighter bound on 32-bit targets.
        if u32::try_from(n_dofs.saturating_sub(1)).is_err()
            || n_dofs > isize::MAX as usize / size_of::<f64>()
        {
            return Err(BuildError::TooManyDofs { n_dofs });
        }
        let n_slots = subdomains.clone().map(<[u32]>::len).sum::<usize>();
        if u32::try_from(n_slots.saturating_sub(1)).is_err() {
            return Err(BuildError::TooManyListedDofs { n_listed: n_slots });
        }
        let mut offsets = vec![0usize; n_dofs + 1];
        for &dof in subdomains.clone().flatten() {
            let count = offsets[1..]
                .get_mut(dof as usize)
                .ok_or(BuildError::DofOutOfRange { dof, n_dofs })?;
            *count += 1;
        }
        for g in 0..n_dofs {
            offsets[g + 1] += offsets[g];
        }
        let mut next = offsets[..n_dofs].to_vec();
        let mut slots = vec![0u32; n_slots];
        let mut first_slot = 0;
        for (subdomain, dofs) in subdomains.clone().enumerate() {
            for (slot, &dof) in (first_slot..).zip(dofs) {
                let g = dof as usize;
                let at = next[g];
                // Slots ascend, so only this subdomain can have given `g` one from `first_slot` on.
                if at > offsets[g] && slots[at - 1] as usize >= first_slot {
                    return Err(BuildError::DuplicateDof { subdomain, dof });
                }
                slots[at] = slot as u32;
                next[g] += 1;
            }
            first_slot += dofs.len();
        }
        let weights = overlap_weights(subdomains, n_dofs);
        Ok(Self {
            offsets,
            slots,
            weights,
        })
    }

    /// `local[i] = ω_g global[g]` for `g = dofs[i]`, from `global`'s columns `first..first + K`.
    pub(crate) fn restrict<const K: usize>(
        &self,
        dofs: &[u32],
        global: Pack,
        first: usize,
        local: &mut [[f64; K]],
    ) {
        let (flat, width) = (global.as_flat(), global.width());
        for (local, &g) in local.iter_mut().zip(dofs) {
            let (at, w) = (g as usize * width + first, self.weights[g as usize]);
            let row = flat[at..at + K].first_chunk::<K>().expect("`K` columns");
            *local = row.map(|x| x * w);
        }
    }

    /// `global[g] = Σ ω_g local[s]` over the slots `s` of `g`, summed in ascending `s`, in `global`'s
    /// columns `first..first + K`.
    pub(crate) fn prolongate<const K: usize>(
        &self,
        local: &[[f64; K]],
        global: PackMut,
        first: usize,
    ) {
        debug_assert_eq!(local.len(), self.slots.len());
        debug_assert_eq!(global.rows() + 1, self.offsets.len());
        const CHUNK: usize = 4096;
        let width = global.width();
        let rows = Chunks::equal(global.into_flat(), self.weights.len());
        Threads::All.for_each_chunk(rows, CHUNK, |at, rows| {
            for (g, row) in (at..).zip(rows.into_values().chunks_exact_mut(width)) {
                let (mut sum, w) = ([0.0; K], self.weights[g]);
                for &s in &self.slots[self.offsets[g]..self.offsets[g + 1]] {
                    let row = sum.iter_mut().zip(&local[s as usize]);
                    row.for_each(|(sum, x)| *sum += x * w);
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
        let big = 2f64.powi(60);
        let p = Overlap::new([&[1, 0][..], &[1], &[1]].into_iter(), 3).expect("valid subdomains");
        let mut out = [f64::NAN; 3];
        p.prolongate(&[[1.0], [3.0], [big], [-big]], (&mut out[..]).into(), 0);
        // `1 + 2⁶⁰` rounds to `2⁶⁰`, weighted or not; summed in reverse, DOF 1 would be `1/√3`.
        assert_eq!(out, [3.0, 0.0, 0.0]);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn more_listed_dofs_than_a_u32_indexes_are_refused() {
        let dofs = vec![0; 1 << 20];
        let subdomains = std::iter::repeat_n(&dofs[..], (1 << 12) + 1);
        let n_listed = (1 << 32) + (1 << 20);
        let refused = Overlap::new(subdomains, 1).err();
        assert_eq!(refused, Some(BuildError::TooManyListedDofs { n_listed }));
    }

    const SLOTS: u64 = 400_000;
    const DOFS: u64 = 50_000;

    /// Eight subdomains over every DOF, each in the same hashed order.
    #[fixture]
    fn scattered() -> Overlap {
        let dofs = (0..SLOTS).map(|s| ((s * 2_654_435_761) % DOFS) as u32);
        let dofs: Vec<u32> = dofs.collect();
        Overlap::new(dofs.chunks(DOFS as usize), DOFS as usize).expect("valid subdomains")
    }

    /// Entries spanning 30 decades, so a reordered sum rounds differently.
    #[fixture]
    fn wide_range_local() -> Vec<[f64; 1]> {
        (0..SLOTS as usize)
            .map(|i| [((i * 7919) % 997) as f64 * 10f64.powi((i % 31) as i32 - 15)])
            .collect()
    }

    #[rstest]
    fn the_result_does_not_depend_on_the_pool(scattered: Overlap, wide_range_local: Vec<[f64; 1]>) {
        assert_pool_independent(|| {
            // Into the middle one of three columns.
            let mut global = vec![0.0; 3 * DOFS as usize];
            scattered.prolongate(&wide_range_local, PackMut::new(&mut global, 3), 1);
            global.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        });
    }
}
