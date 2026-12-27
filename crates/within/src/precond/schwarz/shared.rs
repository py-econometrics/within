//! The subdomain of a slope covariate `z` two terms share, or nearly do.
//!
//! Raising every slope of one term on `z` and lowering every slope of the other leaves the fit alone,
//! and slow variants of that shift hardly change it. Over `z` itself the two terms' slopes couple
//! through a graph Laplacian with that shift as its null vector. Over each term's orthogonalized
//! slopes no pair block holds it: centring `z` per level spreads it over intercepts and slopes. So
//! the pair gets one more subdomain over all of them, whose local solve is `T B Tᵀ`: `B` the
//! Laplacian's approximate inverse, `T` a slope on `z` in the solve coordinates.

use approx_chol::ApproxInverse;
use schwarz_precond::{LocalSolveError, MemStack, PackMut, StackReq, Subdomain, Threads};
use serde::{Deserialize, Serialize};

use super::{solve_pair, BlockSolver};
use crate::system::{ReducedDesign, SharedSlope};

/// The local solve `T B Tᵀ`.
#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "(Box<ApproxInverse>, Vec<(u32, f64)>)")]
pub(in crate::precond) struct SharedSolver {
    pub(super) inverse: Box<ApproxInverse>,
    /// `T`'s one entry per unknown: its vertex, and how far a slope of 1 there moves it.
    pub(super) lift: Vec<(u32, f64)>,
}

impl TryFrom<(Box<ApproxInverse>, Vec<(u32, f64)>)> for SharedSolver {
    type Error = &'static str;

    fn try_from(
        (inverse, lift): (Box<ApproxInverse>, Vec<(u32, f64)>),
    ) -> Result<Self, Self::Error> {
        if lift.iter().any(|t| t.0 as usize >= inverse.n()) {
            return Err("a shared slope's vertices lie in its factor");
        }
        Ok(Self { inverse, lift })
    }
}

/// `shared`'s subdomain over the kept unknowns of its terms, around the inverse on its vertices.
pub(super) fn subdomain(
    design: &ReducedDesign<'_>,
    shared: &SharedSlope,
    vertices: Subdomain<BlockSolver>,
) -> Subdomain<BlockSolver> {
    let BlockSolver::Pair { inverse } = vertices.solver else {
        unreachable!("a pair block's solver")
    };
    let to_u32 = |k: usize| u32::try_from(k).expect("the DOF space fits u32");
    let (mut dofs, mut lift, mut start) = (Vec::new(), Vec::new(), 0);
    // In term order, as the vertices.
    for (term, block) in design.unknowns().blocks() {
        let Some(side) = shared.slopes.iter().position(|c| c.term == term) else {
            continue;
        };
        let n_levels = design.layout().term(term).n_levels();
        let fit = &shared.coefficients[side];
        for (k, (dof, &t)) in block.zip(fit).enumerate() {
            // An absorbed column's coordinate stays 0.
            let t = if design.diagonal()[dof] > 0.0 { t } else { 0.0 };
            lift.push((to_u32(start + k % n_levels), t));
            dofs.push(to_u32(dof));
        }
        start += n_levels;
    }
    let solver = BlockSolver::Shared(SharedSolver { inverse, lift });
    Subdomain { dofs, solver }
}

/// Rescales every shared slope's `T` to undo how the overlap weighs its unknowns against each other.
/// An unknown in `c` subdomains weighs `1/√c`: over unknowns of different `c` the shift would no
/// longer leave the fit alone. With `√(c / max c)` on top, each weighs `1/√(max c)`.
pub(super) fn balance(subdomains: &mut [Subdomain<BlockSolver>], n_dofs: usize) {
    let mut counts = vec![0u32; n_dofs];
    for &dof in subdomains.iter().flat_map(|s| &s.dofs) {
        counts[dof as usize] += 1;
    }
    for Subdomain { dofs, solver } in subdomains {
        if let BlockSolver::Shared(shared) = solver {
            let count = |&dof: &u32| f64::from(counts[dof as usize]);
            let most = dofs.iter().map(count).fold(1.0, f64::max);
            for ((_, t), dof) in shared.lift.iter_mut().zip(&*dofs) {
                *t *= (count(dof) / most).sqrt();
            }
        }
    }
}

impl SharedSolver {
    pub(super) fn scratch(&self, width: usize, threads: Threads) -> StackReq {
        let vertices = StackReq::new::<f64>(self.inverse.n() * width);
        vertices.and(self.inverse.pack_scratch(width, threads))
    }

    /// `x ← T B Tᵀ x`.
    pub(super) fn solve(
        &self,
        x: PackMut,
        threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), LocalSolveError> {
        let width = x.width();
        let x = x.into_flat();
        let (mut z, stack) = stack.make_with(self.inverse.n() * width, |_| 0.0);
        for (x, &(vertex, t)) in x.chunks_exact(width).zip(&self.lift) {
            let z = &mut z[vertex as usize * width..][..width];
            z.iter_mut().zip(x).for_each(|(z, x)| *z += t * x);
        }
        let mut vertices = PackMut::new(&mut z, width);
        solve_pair(&self.inverse, &mut vertices, threads, stack)?;
        for (x, &(vertex, t)) in x.chunks_exact_mut(width).zip(&self.lift) {
            let z = &z[vertex as usize * width..][..width];
            x.iter_mut().zip(z).for_each(|(x, z)| *x = t * z);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::build_subdomains;
    use super::*;
    use crate::config::{LocalSolverConfig, ScalingFailure};
    use crate::design::Design;
    use crate::system::SystemMatrix;
    use crate::Effect;
    use rstest::rstest;
    use schwarz_precond::Operator;

    /// `worker[slopes 0] + firm[slopes 1] + region[slopes 2]`, slope 0 the year, 1 the experience. The
    /// workers are eliminated.
    fn panel(slopes: [&[usize]; 3]) -> ReducedDesign<'static> {
        let rows = || (0..400u32).flat_map(|w| (0..8u32).map(move |t| (w, t)));
        let firm = |w, t| (w / 8 + t / (2 + w % 7)) % 50;
        let region = |(w, t)| (firm(w, t) / 5 + (w * t) % 11 / 10) % 10;
        let levels: [Vec<u32>; 3] = [
            rows().map(|(w, _)| w).collect(),
            rows().map(|(w, t)| firm(w, t)).collect(),
            rows().map(region).collect(),
        ];
        let covariates: [Vec<f64>; 2] = [
            rows().map(|(_, t)| f64::from(2000 + t)).collect(),
            rows().map(|(w, t)| f64::from((w * 31) % 23 + t)).collect(),
        ];
        let effects = levels.iter().zip(slopes).map(|(levels, slopes)| {
            Effect::new(levels, true, slopes.iter().map(|&j| &covariates[j][..])).expect("effect")
        });
        let design = Design::new(effects).expect("valid design").into_owned();
        design.reduce(None).expect("reduces")
    }

    fn shared(subdomains: &[Subdomain<BlockSolver>]) -> Vec<(&[u32], &SharedSolver)> {
        let shared = subdomains.iter().filter_map(|s| match &s.solver {
            BlockSolver::Shared(solver) => Some((&s.dofs[..], solver)),
            _ => None,
        });
        shared.collect()
    }

    /// Raising one term's slopes on the covariate and lowering the other's leaves the fit alone as the
    /// overlap weighs it, however many subdomains each unknown is in.
    #[rstest]
    #[case::with_the_eliminated_term([&[0][..], &[0], &[]], 1)]
    #[case::uneven_overlap([&[][..], &[0, 1], &[0]], 1)]
    #[case::three_terms([&[0][..], &[0], &[0]], 3)]
    fn the_weighted_shift_leaves_the_fit_alone(#[case] slopes: [&[usize]; 3], #[case] n: usize) {
        let design = panel(slopes);
        let built = build_subdomains(&design, &LocalSolverConfig::default()).expect("subdomains");
        assert_eq!(shared(&built.0).len(), n);
        let mut counts = vec![0.0f64; design.unknowns().len()];
        for &dof in built.0.iter().flat_map(|s| &s.dofs) {
            counts[dof as usize] += 1.0;
        }
        let first_term = design
            .unknowns()
            .blocks()
            .next()
            .expect("a kept term")
            .1
            .end;
        let a = SystemMatrix::new(&design);
        for (dofs, solver) in shared(&built.0) {
            let mut x = vec![0.0; counts.len()];
            for (&dof, &(_, t)) in dofs.iter().zip(&solver.lift) {
                let sign = if (dof as usize) < first_term {
                    1.0
                } else {
                    -1.0
                };
                x[dof as usize] = sign * t / counts[dof as usize].sqrt();
            }
            let mut fit = vec![0.0; a.nrows()];
            a.apply(&x, &mut fit).expect("apply");
            let norm = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(
                norm(&fit) < 1e-10 * norm(&x),
                "{:e} of {:e}",
                norm(&fit),
                norm(&x)
            );
        }
    }

    /// Where its scaling fails, the model builds without the block and says nothing.
    #[rstest]
    fn a_block_that_does_not_scale_is_left_out(
        #[values((256, 1), (0, 0))] (max_iterations, expected): (usize, usize),
        #[values(ScalingFailure::Error, ScalingFailure::Warn)] on_failure: ScalingFailure,
    ) {
        let effect = |levels, z| Effect::new(levels, true, [z]).expect("effect");
        let design = Design::new([
            effect(&[0, 0, 1, 1], &[-3.0, -1.0, 1.0, 3.0][..]),
            effect(&[0, 1, 0, 1], &[-2.9, -1.1, 0.9, 3.1][..]),
        ]);
        let design = design.expect("design").reduce(None).expect("reduces");
        let mut config = LocalSolverConfig::default();
        config.scaling.max_iterations = max_iterations;
        config.scaling.on_failure = on_failure;
        let (subdomains, warnings) = build_subdomains(&design, &config).expect("subdomains");
        assert_eq!((shared(&subdomains).len(), warnings.len()), (expected, 0));
    }

    #[test]
    fn a_vertex_outside_the_factor_does_not_decode() {
        let design = panel([&[0], &[0], &[]]);
        let built = build_subdomains(&design, &LocalSolverConfig::default()).expect("subdomains");
        let mut solver = shared(&built.0)[0].1.clone();
        let decodes = |solver: &SharedSolver| {
            let bytes = postcard::to_stdvec(solver).expect("serialize");
            postcard::from_bytes::<SharedSolver>(&bytes).is_ok()
        };
        assert!(decodes(&solver));
        solver.lift[0].0 = solver.inverse.n() as u32;
        assert!(!decodes(&solver));
    }
}
