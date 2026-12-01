//! `M ≈ S⁻¹`: the diagonal and Schwarz preconditioners, read from `diag(S)` and `G`'s pair
//! factors, Schwarz with the rigid coarse correction, and the opaque public [`Preconditioner`]
//! handle.

use schwarz_precond::{MemStack, Operator, StackReq};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

use crate::config::{PreconditionerConfig, RungConfig};
use crate::system::Gramian;
use crate::{BuildError, BuildWarning, CoarseDecline};
use coarse::TwoLevel;
use schwarz::FeSchwarz;

mod coarse;
mod ladder;
mod schwarz;

pub(crate) use ladder::{Current, Ladder, RungInput};

/// Jacobi preconditioner on `diag(S)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct DiagonalPreconditioner {
    inv_diag: Arc<[f64]>,
}

impl Operator for DiagonalPreconditioner {
    fn nrows(&self) -> usize {
        self.inv_diag.len()
    }

    fn ncols(&self) -> usize {
        self.inv_diag.len()
    }

    fn apply_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        _: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        let n = self.inv_diag.len();
        if x.len() != n || y.len() != n {
            return Err(schwarz_precond::SolveError::InvalidInput {
                context: "DiagonalPreconditioner::apply",
                message: format!(
                    "x.len()={}, y.len()={}, expected n_dofs={}",
                    x.len(),
                    y.len(),
                    n
                ),
            });
        }
        for ((yi, &xi), &di) in y.iter_mut().zip(x.iter()).zip(self.inv_diag.iter()) {
            *yi = di * xi;
        }
        Ok(())
    }

    /// A diagonal operator is symmetric (`M^T = M`), so the adjoint is `apply`.
    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.apply_with(x, y, stack)
    }
}

/// The map a solver's preconditioner is, as [`Solver::rung`](crate::Solver::rung) reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Rung {
    /// Jacobi on `diag(S)`.
    Diagonal,
    /// One-level additive Schwarz.
    Schwarz,
    /// Schwarz with the rigid coarse correction.
    Coarse,
}

/// A built map `M⁻¹` and the configuration whose ladder it is a rung of; cloning is O(1).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "PreconditionerWire")]
pub struct Preconditioner {
    config: PreconditionerConfig,
    /// Its position among `config`'s rungs.
    rung: usize,
    map: Map,
    build_duration: Duration,
}

/// The map a rung builds.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum Map {
    // Append only: postcard encodes by declaration order and the fixtures depend on it.
    Diagonal(DiagonalPreconditioner),
    Schwarz(FeSchwarz),
    Coarse(TwoLevel),
}

impl RungConfig<'_> {
    /// Whether this rung can act on the system: Schwarz needs a pair block, and its correction an
    /// anchor term as well.
    fn offers(&self, input: RungInput<'_>) -> bool {
        match self {
            Self::Diagonal => true,
            Self::Schwarz(_) | Self::Coarse(_) => input.gramian().has_pair_blocks(),
            Self::CoarseAbove => input.gramian().has_pair_blocks() && input.has_anchor_term(),
        }
    }

    /// Whether the rung's build in the solve can decline, which its offer at construction cannot
    /// tell: such a rung is built inside the run of the rung below, so a decline keeps that run.
    /// Schwarz also settles without a map where no factor pair builds, an edge main shares; it is
    /// built after the run, as there.
    fn settles_in_solve(&self) -> bool {
        matches!(self, Self::CoarseAbove)
    }

    fn builds(&self, map: &Map) -> bool {
        matches!(
            (self, map),
            (Self::Diagonal, Map::Diagonal(_))
                | (Self::Schwarz(_), Map::Schwarz(_))
                | (Self::Coarse(_), Map::Coarse(_) | Map::Schwarz(_))
                | (Self::CoarseAbove, Map::Coarse(_))
        )
    }

    /// Build the map over `below`, the highest map built under it; `None` when it has nothing to
    /// act on (Schwarz with no pair to act on, a correction with no Schwarz below or no coarse
    /// space). A declined coarse space leaves `Coarse` its one-level Schwarz.
    fn build(
        &self,
        input: RungInput<'_>,
        below: Option<&Map>,
    ) -> Result<(Option<Map>, Vec<BuildWarning>), BuildError> {
        let gramian = input.gramian();
        Ok(match self {
            Self::Diagonal => (Some(Map::Diagonal(diagonal_map(gramian)?)), Vec::new()),
            Self::Schwarz(schwarz) => {
                let (schwarz, warnings) = schwarz::build(gramian, &schwarz.local_solver)?;
                (schwarz.map(Map::Schwarz), warnings)
            }
            Self::Coarse(local_solver) => {
                let (schwarz, mut warnings) = schwarz::build(gramian, local_solver)?;
                let map = schwarz.map(|schwarz| {
                    corrected(&schwarz, input).unwrap_or_else(|reason| {
                        warnings.push(BuildWarning::CoarseDeclined { reason });
                        Map::Schwarz(schwarz)
                    })
                });
                (map, warnings)
            }
            Self::CoarseAbove => match below {
                // The ladder goes on on Schwarz, as where the rung is not offered: no warning.
                Some(Map::Schwarz(schwarz)) => (corrected(schwarz, input).ok(), Vec::new()),
                _ => (None, Vec::new()),
            },
        })
    }
}

/// `schwarz` with the rigid coarse correction, or why the space declines.
fn corrected(schwarz: &FeSchwarz, input: RungInput<'_>) -> Result<Map, CoarseDecline> {
    let space = input.coarse_space()?;
    Ok(Map::Coarse(TwoLevel::new(schwarz.clone(), space)))
}

impl Map {
    fn operator(&self) -> &dyn Operator {
        match self {
            Self::Diagonal(p) => p,
            Self::Schwarz(p) => p.operator(),
            Self::Coarse(p) => p,
        }
    }

    fn rung(&self) -> Rung {
        match self {
            Self::Diagonal(_) => Rung::Diagonal,
            Self::Schwarz(_) => Rung::Schwarz,
            Self::Coarse(_) => Rung::Coarse,
        }
    }
}

#[derive(Deserialize)]
struct PreconditionerWire {
    config: PreconditionerConfig,
    rung: usize,
    map: Map,
    build_duration: Duration,
}

impl TryFrom<PreconditionerWire> for Preconditioner {
    type Error = String;

    fn try_from(wire: PreconditionerWire) -> Result<Self, String> {
        let PreconditionerWire {
            config,
            rung,
            map,
            build_duration,
        } = wire;
        if !config
            .rungs()
            .nth(rung)
            .is_some_and(|(r, _)| r.builds(&map))
        {
            return Err(format!("the map is not rung {rung} of {config:?}"));
        }
        Ok(Self {
            config,
            rung,
            map,
            build_duration,
        })
    }
}

impl Preconditioner {
    /// Stable display name of the map: `"Diagonal"`, `"Additive"` or `"Coarse"`.
    pub fn variant_name(&self) -> &'static str {
        match self.map {
            Map::Diagonal(_) => "Diagonal",
            Map::Schwarz(_) => "Additive",
            Map::Coarse(_) => "Coarse",
        }
    }

    /// The configuration whose ladder this map is a rung of.
    pub fn config(&self) -> PreconditionerConfig {
        self.config.clone()
    }

    // `within` does not re-export `schwarz_precond::Operator`, so these are the only public way.
    /// Number of rows of the underlying linear operator.
    pub fn nrows(&self) -> usize {
        <Self as schwarz_precond::Operator>::nrows(self)
    }

    /// Number of columns of the underlying linear operator.
    pub fn ncols(&self) -> usize {
        <Self as schwarz_precond::Operator>::ncols(self)
    }

    /// Apply the preconditioner: writes `M^{-1} x` into `y`, on a stack allocated for this call.
    pub fn apply(&self, x: &[f64], y: &mut [f64]) -> Result<(), schwarz_precond::SolveError> {
        <Self as Operator>::apply(self, x, y)
    }

    /// What [`apply_with`](Self::apply_with) takes from its stack in the current rayon pool.
    pub fn scratch(&self) -> StackReq {
        <Self as Operator>::scratch(self)
    }

    /// [`apply`](Self::apply) on `stack`, which holds at least [`scratch`](Self::scratch), as
    /// [`MemBuffer::new`](crate::MemBuffer::new) gives; a caller can keep it across applies.
    pub fn apply_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        <Self as Operator>::apply_with(self, x, y, stack)
    }

    /// Time spent building this preconditioner.
    pub fn build_duration(&self) -> Duration {
        self.build_duration
    }
}

impl Operator for Preconditioner {
    fn nrows(&self) -> usize {
        self.map.operator().nrows()
    }

    fn ncols(&self) -> usize {
        self.map.operator().ncols()
    }

    fn scratch(&self) -> StackReq {
        self.map.operator().scratch()
    }

    fn apply_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.map.operator().apply_with(x, y, stack)
    }

    fn apply_adjoint_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.apply_with(x, y, stack)
    }
}

fn diagonal_map(gramian: Gramian<'_>) -> Result<DiagonalPreconditioner, BuildError> {
    let mut diag = gramian.diagonal();

    // A zero diagonal is an unidentified DOF, so the pseudo-inverse keeps it in the null space.
    for (index, d) in diag.iter_mut().enumerate() {
        if *d == 0.0 {
            continue;
        }
        let inv = 1.0 / *d;
        if !inv.is_finite() {
            return Err(BuildError::SingularDiagonal { index });
        }
        *d = inv;
    }

    Ok(DiagonalPreconditioner {
        inv_diag: Arc::from(diag),
    })
}
