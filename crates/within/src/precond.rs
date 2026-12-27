//! `M ≈ S⁻¹`: the diagonal and Schwarz preconditioners, read from `diag(S)` and `G`'s pair
//! factors, and the opaque public [`Preconditioner`] handle.

use schwarz_precond::{MemStack, Operator, Pack, PackMut, StackReq};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

use crate::config::{PreconditionerConfig, Rung};
use crate::system::ReducedDesign;
use crate::{BuildError, BuildWarning};
use schwarz::SchwarzMap;

mod ladder;
mod schwarz;

pub(crate) use ladder::{Current, Ladder};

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
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        let n = self.inv_diag.len();
        if x.rows() != n || y.rows() != n {
            return Err(schwarz_precond::SolveError::InvalidInput {
                context: "DiagonalPreconditioner::apply",
                message: format!(
                    "x.len()={}, y.len()={}, expected {} kept unknowns",
                    x.rows(),
                    y.rows(),
                    n
                ),
            });
        }
        x.by_column(y, stack, |x, y, _| {
            for ((yi, &xi), &di) in y.iter_mut().zip(x.iter()).zip(self.inv_diag.iter()) {
                *yi = di * xi;
            }
            Ok(())
        })
    }

    /// A diagonal operator is symmetric (`M^T = M`), so the adjoint is `apply`.
    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.apply_with(x, y, stack)
    }
}

/// A built map `M⁻¹` and the configuration whose ladder it is a rung of; cloning is O(1).
///
/// It acts on the kept unknowns, those left after the largest term is eliminated: `nrows` and
/// `ncols` count them, and there are fewer than the design's `n_dofs`.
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
    Schwarz(Arc<SchwarzMap>),
}

impl Rung<'_> {
    /// Separate from any build so a deferred rung can reject its config at construction.
    fn validate(&self) -> Result<(), BuildError> {
        match self {
            Self::Diagonal => Ok(()),
            Self::Schwarz(schwarz) => schwarz::scaling_policy(&schwarz.local_solver).map(|_| ()),
        }
    }

    /// Whether this rung can act on the system: Schwarz needs a pair block. Every kept channel
    /// pairs with one of `e`'s, so its level subdomain never comes without one.
    fn offers(&self, design: &ReducedDesign<'_>) -> bool {
        match self {
            Self::Diagonal => true,
            Self::Schwarz(_) => schwarz::has_pair_blocks(design),
        }
    }

    fn builds(&self, map: &Map) -> bool {
        matches!(
            (self, map),
            (Self::Diagonal, Map::Diagonal(_)) | (Self::Schwarz(_), Map::Schwarz(_))
        )
    }

    /// What a log calls it.
    fn kind(&self) -> &'static str {
        match self {
            Self::Diagonal => "diagonal",
            Self::Schwarz(_) => "schwarz",
        }
    }

    /// Build the map in a rung scope inside `scope`, the rung counting a Schwarz build's domains,
    /// which a bar above it shows; `None` when it has
    /// nothing to act on (Schwarz with no subdomain).
    fn build(
        &self,
        design: &ReducedDesign<'_>,
        scope: &inflight::Scope<'_, crate::Step>,
    ) -> Result<(Option<Map>, Vec<BuildWarning>), BuildError> {
        scope.within(crate::Step::Rung { kind: self.kind() }, |rung| {
            Ok(match self {
                Self::Diagonal => {
                    let map = diagonal_map(design)?;
                    rung.debug(|| crate::Note::Diagonal {
                        pinned: design.absorbed(),
                    });
                    (Some(Map::Diagonal(map)), Vec::new())
                }
                Self::Schwarz(schwarz) => {
                    let (schwarz, warnings) = schwarz::build(design, &schwarz.local_solver, rung)?;
                    (schwarz.map(|map| Map::Schwarz(Arc::new(map))), warnings)
                }
            })
        })
    }
}

impl Map {
    fn operator(&self) -> &dyn Operator {
        match self {
            Self::Diagonal(p) => p,
            Self::Schwarz(p) => &**p,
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
    /// Stable display name of the map: `"Diagonal"` or `"Additive"`.
    pub fn variant_name(&self) -> &'static str {
        match self.map {
            Map::Diagonal(_) => "Diagonal",
            Map::Schwarz(_) => "Additive",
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
        <Self as Operator>::scratch(self, 1)
    }

    /// [`apply`](Self::apply) on `stack`, which holds at least [`scratch`](Self::scratch), as
    /// [`MemBuffer::new`](crate::MemBuffer::new) gives; a caller can keep it across applies.
    pub fn apply_with(
        &self,
        x: &[f64],
        y: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        <Self as Operator>::apply_with(self, x.into(), y.into(), stack)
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

    fn scratch(&self, width: usize) -> StackReq {
        self.map.operator().scratch(width)
    }

    fn apply_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.map.operator().apply_with(x, y, stack)
    }

    fn apply_adjoint_with(
        &self,
        x: Pack,
        y: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), schwarz_precond::SolveError> {
        self.map.operator().apply_adjoint_with(x, y, stack)
    }
}

fn diagonal_map(design: &ReducedDesign<'_>) -> Result<DiagonalPreconditioner, BuildError> {
    let mut diag = design.diagonal().to_vec();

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
