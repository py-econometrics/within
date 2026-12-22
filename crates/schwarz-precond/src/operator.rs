//! [`Operator`], what a solve applies, and [`OperatorKernel`], an operator written for `K` columns
//! at once.

#[cfg(test)]
mod tests;

use dyn_stack::{MemStack, StackReq};
use inflight::pack::Packing;
use inflight::with_width;

use crate::error::SolveError;
use crate::lsmr::power_floor;
use crate::{Pack, PackMut};

/// A linear operator with its adjoint, applied to a [`Pack`] of one or more columns; both applies
/// are fallible for one uniform `?` path.
///
/// An apply takes `x` of [`ncols`](Self::ncols) rows (`nrows` for the adjoint) and `y` of the
/// other side's, both of one width, and writes every entry of `y`. The caller chooses the width,
/// any from 1, and each column gets the bits it would get alone. Working memory comes from the
/// `stack` the caller lends; the thread limit is the rayon pool the apply runs in.
///
/// An operator with a kernel for several columns at once implements [`OperatorKernel`] in place of
/// this trait. One with a kernel for a single column implements this trait and runs the kernel on
/// each through [`Pack::by_column`]; so does one that hands its pack on to other operators.
pub trait Operator: Send + Sync {
    /// Number of rows in the operator.
    fn nrows(&self) -> usize;
    /// Number of columns in the operator.
    fn ncols(&self) -> usize;
    /// What one apply of `width` columns, either side, takes from its stack.
    ///
    /// An operator that runs a kernel through [`Pack::by_column`] takes what
    /// [`Pack::by_column_scratch`] states; one that applies another includes the other's at the
    /// width it hands on, or the inner apply panics on a stack too small.
    fn scratch(&self, width: usize) -> StackReq;
    /// Computes `Y = A X`; `stack` holds at least [`scratch`](Self::scratch) of `x`'s width,
    /// aligned as it states, which [`MemBuffer::new`](crate::MemBuffer::new) gives.
    fn apply(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError>;
    /// Computes `Y = Aᵀ X`; symmetric operators should delegate to `apply`.
    fn apply_adjoint(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError>;
    /// A floor `ν ≤ ‖A‖₂`, which [`mlsmr`](crate::mlsmr) certifies a stop against.
    ///
    /// The default runs a few steps of power iteration on `AᵀA` from a fixed start, costing that
    /// many applies of each side. Override it when something cheaper or tighter is known, such as
    /// the largest column norm. A loose floor only makes certification stricter; one above `‖A‖₂`
    /// would certify unsolved stops.
    fn norm_floor(&self) -> Result<f64, SolveError> {
        power_floor(self)
    }
}

/// An [`Operator`] written once for `K` columns side by side: row `i` of `x` holds entry `i` of
/// each. Every kernel is an [`Operator`]: an apply checks its sides against
/// [`shape`](Self::shape), cuts the columns into packs, and runs each pack at its own `K`, which is
/// 1 to 8.
///
/// Each column must get the bits it would get alone, at every `K`. The [crate's example](crate)
/// implements one.
pub trait OperatorKernel: Send + Sync {
    /// Its rows and columns: [`Operator::nrows`] and [`Operator::ncols`].
    fn shape(&self) -> (usize, usize);
    /// What one apply of `K` columns, either side, takes from its stack; a kernel that applies
    /// another operator includes the other's.
    fn scratch_columns<const K: usize>(&self) -> StackReq {
        StackReq::EMPTY
    }
    /// Computes `Y = A X`, writing every entry of `y`, which comes in holding anything.
    fn apply_columns<const K: usize>(
        &self,
        x: &[[f64; K]],
        y: &mut [[f64; K]],
        stack: &mut MemStack,
    ) -> Result<(), SolveError>;
    /// Computes `Y = Aᵀ X`, writing every entry of `y`, which comes in holding anything.
    fn apply_adjoint_columns<const K: usize>(
        &self,
        x: &[[f64; K]],
        y: &mut [[f64; K]],
        stack: &mut MemStack,
    ) -> Result<(), SolveError>;
    /// The [`Operator::norm_floor`] it knows; without one it is measured.
    fn known_norm_floor(&self) -> Option<f64> {
        None
    }
}

/// How a kernel's columns are cut: into packs of the widths [`with_width`] dispatches.
pub(crate) const PACKING: Packing = Packing::even();

impl<A: OperatorKernel> Operator for A {
    fn nrows(&self) -> usize {
        self.shape().0
    }

    fn ncols(&self) -> usize {
        self.shape().1
    }

    fn scratch(&self, width: usize) -> StackReq {
        if width > PACKING.max_width() {
            return pack_by_pack_scratch(self, width);
        }
        with_width!(width, K => self.scratch_columns::<K>())
    }

    fn apply(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        let (nrows, ncols) = self.shape();
        check_sides(&x, &y, (ncols, nrows))?;
        if x.width() > PACKING.max_width() {
            return pack_by_pack(x, y, stack, &|x, y, stack| self.apply(x, y, stack));
        }
        with_width!(x.width(), K => self.apply_columns::<K>(x.as_rows(), y.into_rows(), stack))
    }

    fn apply_adjoint(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        let (nrows, ncols) = self.shape();
        check_sides(&x, &y, (nrows, ncols))?;
        if x.width() > PACKING.max_width() {
            return pack_by_pack(x, y, stack, &|x, y, stack| self.apply_adjoint(x, y, stack));
        }
        with_width!(x.width(), K => self.apply_adjoint_columns::<K>(x.as_rows(), y.into_rows(), stack))
    }

    fn norm_floor(&self) -> Result<f64, SolveError> {
        match self.known_norm_floor() {
            Some(floor) => Ok(floor),
            None => power_floor(self),
        }
    }
}

/// Applies to more columns than a kernel takes at once: a pack at a time, copied out and back.
fn pack_by_pack(
    x: Pack,
    y: PackMut,
    stack: &mut MemStack,
    apply: &dyn Fn(Pack, PackMut, &mut MemStack) -> Result<(), SolveError>,
) -> Result<(), SolveError> {
    let (rows_in, rows_out, columns) = (x.rows(), y.rows(), x.width());
    let y = y.into_flat();
    let widest = PACKING.max_width();
    let (mut from, stack) = stack.make_with(rows_in * widest, |_| 0.0);
    let (mut to, stack) = stack.make_with(rows_out * widest, |_| 0.0);
    let mut first = 0;
    for (width, _) in PACKING.packs(columns) {
        let (from, to) = (&mut from[..rows_in * width], &mut to[..rows_out * width]);
        for (pack, row) in from
            .chunks_exact_mut(width)
            .zip(x.as_flat().chunks_exact(columns))
        {
            pack.copy_from_slice(&row[first..first + width]);
        }
        apply(Pack::new(from, width), PackMut::new(to, width), stack)?;
        for (row, pack) in y.chunks_exact_mut(columns).zip(to.chunks_exact(width)) {
            row[first..first + width].copy_from_slice(pack);
        }
        first += width;
    }
    Ok(())
}

/// What [`pack_by_pack`] takes from its stack: a pack a side, and the widest pack's own apply.
fn pack_by_pack_scratch(op: &dyn Operator, columns: usize) -> StackReq {
    let copies = StackReq::new::<f64>((op.nrows() + op.ncols()) * PACKING.max_width());
    let packs = PACKING.packs(columns).map(|(width, _)| op.scratch(width));
    copies.and(StackReq::any_of(&packs.collect::<Vec<_>>()))
}

/// Refuses an apply from other than `rows_in` rows into `rows_out`, or between two widths.
fn check_sides(
    x: &Pack,
    y: &PackMut,
    (rows_in, rows_out): (usize, usize),
) -> Result<(), SolveError> {
    if (x.rows(), y.rows()) == (rows_in, rows_out) && x.width() == y.width() {
        return Ok(());
    }
    Err(SolveError::InvalidInput {
        context: "Operator::apply",
        message: format!(
            "x is {}x{} and y {}x{}, expected {rows_in} rows into {rows_out}, of one width",
            x.rows(),
            x.width(),
            y.rows(),
            y.width()
        ),
    })
}
