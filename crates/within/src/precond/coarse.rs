//! The `Coarse` rung's map: one-level Schwarz `B` balanced by the rigid coarse solve `Q = Z X Zᵀ`,
//! `X` the coarse factor's generalized inverse of `S₀ = ZᵀSZ` (null pivots dropped):
//! `M = Q + (I − QS) B (I − SQ)`. It is exact on the coarse space up to `S`'s null space:
//! `M S Z g = Z g` plus a term in null(`S`), which `S M S` and LSMR do not see.

use std::sync::Arc;

use schwarz_precond::{MemStack, Operator, SolveError, StackReq};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::schwarz::FeSchwarz;
use crate::system::CoarseSpace;

/// `B` and the coarse space `Q` reads; cloning is O(1).
#[derive(Clone)]
pub(super) struct TwoLevel {
    one_level: FeSchwarz,
    coarse: Arc<CoarseSpace>,
}

impl TwoLevel {
    pub(super) fn new(one_level: FeSchwarz, coarse: CoarseSpace) -> Self {
        Self {
            one_level,
            coarse: Arc::new(coarse),
        }
    }
}

impl std::fmt::Debug for TwoLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwoLevel")
            .field("one_level", &self.one_level)
            .field("n_columns", &self.coarse.n_columns())
            .finish()
    }
}

const NOT_PERSISTED: &str = "a Coarse preconditioner does not serialize yet (#574)";

impl Serialize for TwoLevel {
    fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom(NOT_PERSISTED))
    }
}

impl<'de> Deserialize<'de> for TwoLevel {
    fn deserialize<D: Deserializer<'de>>(_: D) -> Result<Self, D::Error> {
        Err(serde::de::Error::custom(NOT_PERSISTED))
    }
}

impl Operator for TwoLevel {
    fn nrows(&self) -> usize {
        self.one_level.operator().nrows()
    }

    fn ncols(&self) -> usize {
        self.one_level.operator().ncols()
    }

    /// `Zᵀx` and the coarse solves' right-hand sides, `x − SZ c`, then `B`'s or the coarse
    /// space's own.
    fn scratch(&self) -> StackReq {
        let (n, m) = (self.nrows(), self.coarse.n_columns());
        let own = self
            .one_level
            .operator()
            .scratch()
            .or(self.coarse.scratch());
        StackReq::new::<f64>(m)
            .and(StackReq::new::<f64>(m))
            .and(StackReq::new::<f64>(n))
            .and(own)
    }

    /// `y = Z c + (I − Z X (SZ)ᵀ) B (x − SZ c)` with `c = X Zᵀx`.
    fn apply_with(&self, x: &[f64], y: &mut [f64], stack: &mut MemStack) -> Result<(), SolveError> {
        let n = self.nrows();
        if x.len() != n || y.len() != n {
            return Err(SolveError::InvalidInput {
                context: "TwoLevel::apply",
                message: format!(
                    "x.len()={}, y.len()={}, expected n_dofs={n}",
                    x.len(),
                    y.len()
                ),
            });
        }
        let (coarse, m) = (&self.coarse, self.coarse.n_columns());
        let (mut c, stack) = stack.make_with(m, |_| 0.0);
        let (mut d, stack) = stack.make_with(m, |_| 0.0);
        let (mut t, stack) = stack.make_with(n, |i| x[i]);
        coarse.z_t_mul(x, &mut c);
        coarse.solve(&mut c, stack);
        coarse.sub_sz(&c, &mut t, stack);
        self.one_level.operator().apply_with(&t, y, stack)?;
        coarse.sz_t_mul(y, &mut d, stack);
        coarse.solve(&mut d, stack);
        for (c, d) in c.iter_mut().zip(d.iter()) {
            *c -= d;
        }
        coarse.add_z(&c, y);
        Ok(())
    }

    /// `M` is symmetric: `(I − QS)ᵀ = I − SQ`.
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_with(x, y, stack)
    }
}

#[cfg(test)]
mod tests {
    use faer::{Mat, Side};

    use super::*;
    use crate::config::{LocalSolverConfig, RungConfig};
    use crate::precond::{Map, Rung, RungInput};
    use crate::system::{panel, ReducedDesign, SystemMatrix};
    use crate::{BuildWarning, CoarseDecline};

    /// `Coarse`'s map on `design`, and its warnings.
    fn build(design: &ReducedDesign<'_>) -> (Map, Vec<BuildWarning>) {
        let local_solver = LocalSolverConfig::default();
        let built = RungConfig::Coarse(&local_solver).build(RungInput::new(design), None);
        let (map, warnings) = built.unwrap();
        (map.expect("a pair to act on"), warnings)
    }

    /// The `rows × cols` matrix of `f`, column by column.
    fn dense(rows: usize, cols: usize, f: impl Fn(&[f64], &mut [f64])) -> Mat<f64> {
        let mut out = Mat::zeros(rows, cols);
        for j in 0..cols {
            let (mut e, mut y) = (vec![0.0; cols], vec![0.0; rows]);
            e[j] = 1.0;
            f(&e, &mut y);
            (0..rows).for_each(|i| out[(i, j)] = y[i]);
        }
        out
    }

    /// `S M S` against `M = Q + (I − QS) B (I − SQ)` formed densely, `Q = Z S₀⁺ Zᵀ` from `S₀ = ZᵀSZ`'s
    /// eigenpairs: the factor's generalized inverse may differ from `S₀⁺` only where `S` is null,
    /// which `S M S` drops.
    #[test]
    fn the_two_level_map_is_its_dense_form() {
        let panel = panel(12, 2, 6, 7);
        let design = panel.design(1, true, false);
        let (Map::Coarse(map), _) = build(&design) else {
            panic!("the space builds")
        };
        let (n, m, a) = (
            map.nrows(),
            map.coarse.n_columns(),
            SystemMatrix::new(&design),
        );
        let s = dense(n, n, |x, y| {
            let mut ax = vec![0.0; a.nrows()];
            a.apply(x, &mut ax).unwrap();
            a.apply_adjoint(&ax, y).unwrap();
        });
        let b = dense(n, n, |x, y| map.one_level.operator().apply(x, y).unwrap());
        let z = dense(n, m, |c, y| map.coarse.add_z(c, y));
        let evd = (z.transpose() * &s * &z)
            .self_adjoint_eigen(Side::Lower)
            .unwrap();
        let (u, theta) = (evd.U(), evd.S().column_vector());
        let live: Vec<usize> = (0..m)
            .filter(|&k| theta[k] > 1e-10 * theta[m - 1])
            .collect();
        let s0_inv = Mat::from_fn(m, m, |i, j| {
            live.iter()
                .map(|&k| u[(i, k)] * u[(j, k)] / theta[k])
                .sum::<f64>()
        });
        let (q, id) = (&z * &s0_inv * z.transpose(), Mat::<f64>::identity(n, n));
        let reference = &q + (&id - &q * &s) * &b * (&id - &s * &q);
        let built = dense(n, n, |x, y| map.apply(x, y).unwrap());
        let (got, want) = (&s * &built * &s, &s * &reference * &s);
        let error = (&got - &want).norm_l2() / want.norm_l2();
        // Measured: 2.0e-14; 8 of `S₀`'s 24 eigenvalues null (≤ 1.3e-16 of the largest, the live
        // ≥ 1.3e-3), where `M` itself differs from the reference by 40: the factor's inverse is
        // reflexive, not `S₀⁺`.
        assert!(!live.is_empty() && error <= 1e-12, "{error:e}");
        for (x, y) in [(n - 1, n), (n, n + 1)] {
            let error = map.apply(&vec![1.0; x], &mut vec![0.0; y]).unwrap_err();
            assert!(matches!(error, SolveError::InvalidInput { .. }), "{error}");
        }
    }

    /// The dot test: `⟨M x, y⟩ = ⟨x, Mᵀ y⟩` with `Mᵀ` through `apply_adjoint`, on a weighted panel.
    #[test]
    fn the_two_level_map_passes_the_dot_test() {
        let panel = panel(12, 2, 6, 7);
        let (Map::Coarse(map), _) = build(&panel.design(1, true, true)) else {
            panic!("the space builds")
        };
        let n = map.nrows();
        let x: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let y: Vec<f64> = (0..n).map(|i| (3.0 * i as f64).cos()).collect();
        let (mut mx, mut mty) = (vec![0.0; n], vec![0.0; n]);
        map.apply(&x, &mut mx).unwrap();
        map.apply_adjoint(&y, &mut mty).unwrap();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let gap = (dot(&mx, &y) - dot(&x, &mty)).abs() / (dot(&mx, &mx) * dot(&y, &y)).sqrt();
        // Measured: 7.2e-16.
        assert!(gap <= 1e-12, "{gap:e}");
    }

    /// `Coarse` keeps its space, which refuses to serialize; on intercepts alone the rows glue
    /// nothing live, so it keeps one-level Schwarz, which serializes, and says why.
    #[test]
    fn coarse_builds_its_space_or_says_why_not() {
        let panel = panel(12, 2, 6, 7);
        let (map, warnings) = build(&panel.design(1, true, false));
        assert_eq!((map.rung(), &warnings[..]), (Rung::Coarse, &[][..]));
        assert!(postcard::to_stdvec(&map).is_err());
        let (map, warnings) = build(&panel.design(0, false, false));
        let declined = [BuildWarning::CoarseDeclined {
            reason: CoarseDecline::NoLiveColumn,
        }];
        assert_eq!((map.rung(), &warnings[..]), (Rung::Schwarz, &declined[..]));
        assert!(postcard::to_stdvec(&map).is_ok());
    }
}
