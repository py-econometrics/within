//! `M ≈ S⁻¹`: the diagonal and Schwarz preconditioners, read from `diag(S)` and `G`'s pair
//! factors, and the opaque public [`Preconditioner`] handle.

use inflight::parallel::{Chunks, Threads};
use inflight::{Control, Scope};
use schwarz_precond::{MemStack, Operator, Pack, PackMut, StackReq};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::config::{PreconditionerConfig, Rung};
use crate::system::ReducedDesign;
use crate::{BuildError, BuildWarning, Step, PAR_THRESHOLD};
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
        _: &mut MemStack,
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
        let (x, width) = (x.as_flat(), x.width());
        let rows = (Chunks::equal(y.into_flat(), n), &self.inv_diag[..]);
        Threads::All.for_each_chunk(rows, PAR_THRESHOLD.div_ceil(width), |at, (y, d)| {
            let y = y.into_values().chunks_exact_mut(width);
            let x = x[at * width..].chunks_exact(width);
            for ((y, x), d) in y.zip(x).zip(d) {
                y.iter_mut().zip(x).for_each(|(y, x)| *y = d * x);
            }
        });
        Ok(())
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

    /// Build the map; `None` when it has nothing to act on (Schwarz with no subdomain).
    fn build(
        &self,
        design: &ReducedDesign<'_>,
        scope: &Scope<'_, Step>,
    ) -> Result<(Option<Map>, Vec<BuildWarning>), BuildError> {
        Ok(match self {
            Self::Diagonal => (Some(Map::Diagonal(diagonal_map(design)?)), Vec::new()),
            Self::Schwarz(schwarz) => {
                // Its stages can be stopped, and are not heard.
                let (schwarz, warnings) = scope.nest(|control: Control<'_, Step>| {
                    let control = Control::new(control.interrupt(), &());
                    schwarz::build(design, &schwarz.local_solver, control)
                })?;
                (schwarz.map(|map| Map::Schwarz(Arc::new(map))), warnings)
            }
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
}

impl TryFrom<PreconditionerWire> for Preconditioner {
    type Error = String;

    fn try_from(wire: PreconditionerWire) -> Result<Self, String> {
        let PreconditionerWire { config, rung, map } = wire;
        if !config
            .rungs()
            .nth(rung)
            .is_some_and(|(r, _)| r.builds(&map))
        {
            return Err(format!("the map is not rung {rung} of {config:?}"));
        }
        Ok(Self { config, rung, map })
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

#[cfg(test)]
mod tests {
    use super::*;
    use inflight::parallel::testing::assert_pool_independent;
    use schwarz_precond::MemBuffer;

    #[test]
    fn the_diagonal_scales_each_row_of_a_block_on_any_pool() {
        let n = 3 * PAR_THRESHOLD;
        let inv_diag = (0..n).map(|i| i as f64).collect();
        let diagonal = DiagonalPreconditioner { inv_diag };
        for width in [1, 8, 11] {
            let x: Vec<f64> = (0..n * width).map(|i| 1.0 + i as f64).collect();
            assert_pool_independent(|| {
                let mut y = vec![f64::NAN; n * width];
                let mut buffer = MemBuffer::new(diagonal.scratch(width));
                let (x, out) = (Pack::new(&x, width), PackMut::new(&mut y, width));
                let applied = diagonal.apply_with(x, out, MemStack::new(&mut buffer));
                applied.expect("sizes agree");
                assert!((0..n * width).all(|i| y[i] == (i / width) as f64 * x.as_flat()[i]));
            });
        }
    }
}
