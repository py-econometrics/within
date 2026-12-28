//! How the subdomains overlap: their weights, the restrictions `ωᵢ Rᵢ`, and the prolongation `Σ Rᵢᵀ`
//! that sums in a fixed order.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use inflight::parallel::{Chunks, Threads};

use crate::error::BuildError;
use crate::{Pack, PackMut};

/// For each DOF, the slots of the stacked local vector holding it, in ascending slot order.
pub(crate) struct Overlap {
    offsets: Vec<usize>,
    slots: Vec<u32>,
    /// `ωᵢ`, one per subdomain, as weights that differ within one distort its local solve.
    weights: Vec<f64>,
}

impl Overlap {
    /// `subdomains` yields each one's DOFs, whose slots follow each other in that order.
    pub(crate) fn new<'a>(
        subdomains: impl Iterator<Item = &'a [u32]> + Clone,
        n_dofs: usize,
    ) -> Result<Self, BuildError> {
        // The last DOF's index must fit `u32`, and what `fair_weights` holds per DOF, the widest array,
        // the address space, which is the tighter bound on 32-bit targets.
        if u32::try_from(n_dofs.saturating_sub(1)).is_err()
            || n_dofs > isize::MAX as usize / size_of::<(f64, u32)>()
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
        let weights = fair_weights(subdomains, &offsets);
        Ok(Self {
            offsets,
            slots,
            weights,
        })
    }

    /// `local[i] = ω global[dofs[i]]`, `ω` the weight of `subdomain`, whose DOFs are `dofs`, from
    /// `global`'s columns `first..first + K`.
    pub(crate) fn restrict<const K: usize>(
        &self,
        subdomain: usize,
        dofs: &[u32],
        global: Pack,
        first: usize,
        local: &mut [[f64; K]],
    ) {
        let (flat, width, weight) = (global.as_flat(), global.width(), self.weights[subdomain]);
        for (local, &g) in local.iter_mut().zip(dofs) {
            let at = g as usize * width + first;
            let row = local.iter_mut().zip(&flat[at..at + K]);
            row.for_each(|(local, x)| *local = weight * x);
        }
    }

    /// `global[g] = Σ local[s]` over the slots `s` of `g`, summed in ascending `s`, in `global`'s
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
        let (n_dofs, width) = (global.rows(), global.width());
        let rows = Chunks::equal(global.into_flat(), n_dofs);
        Threads::All.for_each_chunk(rows, CHUNK, |at, rows| {
            for (g, row) in (at..).zip(rows.into_values().chunks_exact_mut(width)) {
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

/// The max-min fair weights of `subdomains`: one each, adding up to at most 1 on every DOF, the
/// least as large as it can be, then the next. So each has a DOF whose weights add up to 1 and on
/// which no weight is larger, or no DOF and weight 1, and with every DOF in `c` subdomains all are
/// `1/c`. DOF `g` is in `offsets[g + 1] - offsets[g]` of them.
fn fair_weights<'a>(subdomains: impl Iterator<Item = &'a [u32]>, offsets: &[usize]) -> Vec<f64> {
    // What each DOF's settled subdomains leave of its 1, and how many unsettled ones share that.
    let counts = offsets.windows(2).map(|w| w[1] - w[0]);
    let mut left: Vec<(f64, u32)> = counts.map(|count| (1.0, count as u32)).collect();
    let subdomains: Vec<&[u32]> = subdomains.collect();
    let mut weights = vec![0.0; subdomains.len()];
    // The least share settles first. Shares only grow as others settle, so an outdated one is a
    // lower bound, and brought up to date once it is the least. As bits, floats from 0 on keep
    // their order.
    let outdated = (0..subdomains.len()).map(|i| Reverse((0.0f64.to_bits(), i)));
    let mut unsettled: BinaryHeap<_> = outdated.collect();
    while let Some(Reverse((bits, i))) = unsettled.pop() {
        let least = f64::from_bits(bits);
        let shares = subdomains[i].iter().map(|&dof| {
            let (rest, sharing) = left[dof as usize];
            rest / f64::from(sharing)
        });
        let share = shares.fold(1.0, f64::min);
        // Equal shares can be a rounding apart.
        if share > least * (1.0 + 1e-12) {
            unsettled.push(Reverse((share.to_bits(), i)));
            continue;
        }
        weights[i] = least;
        for &dof in subdomains[i] {
            let (rest, sharing) = &mut left[dof as usize];
            *rest -= least;
            *sharing -= 1;
        }
    }
    weights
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
        // `1 + 2⁶⁰` rounds to `2⁶⁰`; summed in reverse, DOF 1 would be 1.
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

    #[rstest]
    #[case::even(&[&[0, 1][..], &[1, 2], &[2, 0]], &[0.5; 3])]
    // DOF 1 is full first, at three times 1/3; the last then has the 2/3 left on DOF 0.
    #[case::with_room_left(&[&[0, 1][..], &[1], &[1], &[0]], &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0])]
    #[case::without_dofs(&[&[][..], &[3]], &[1.0; 2])]
    fn weights_are_max_min_fair(#[case] subdomains: &[&[u32]], #[case] expected: &[f64]) {
        let overlap = Overlap::new(subdomains.iter().copied(), 4).expect("valid subdomains");
        let weights = overlap.weights;
        assert_eq!(weights.len(), expected.len());
        for (weight, expected) in weights.iter().zip(expected) {
            assert!((weight - expected).abs() < 1e-15, "{weights:?}");
        }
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
