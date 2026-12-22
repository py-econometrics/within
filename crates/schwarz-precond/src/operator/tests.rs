//! What the blanket impl adds to a kernel: any number of columns, on the scratch it states, and
//! sides checked before the kernel reads them.

use rstest::rstest;

use super::*;
use crate::MemBuffer;

/// A dense rectangular kernel that folds each output row on its stack.
struct Dense {
    ncols: usize,
    rows: Vec<Vec<f64>>,
}

impl Dense {
    fn new(nrows: usize, ncols: usize) -> Self {
        let entry = |i: usize, j: usize| 1.0 / (1 + i * ncols + j) as f64;
        let rows = (0..nrows)
            .map(|i| (0..ncols).map(|j| entry(i, j)).collect())
            .collect();
        Self { ncols, rows }
    }

    fn fold<const K: usize>(
        x: &[[f64; K]],
        y: &mut [[f64; K]],
        stack: &mut MemStack,
        entry: impl Fn(usize, usize) -> f64,
    ) {
        for (i, y) in y.iter_mut().enumerate() {
            let (mut sum, _) = stack.make_with(1, |_| [0.0; K]);
            for (j, x) in x.iter().enumerate() {
                for (sum, x) in sum[0].iter_mut().zip(x) {
                    *sum += entry(i, j) * x;
                }
            }
            *y = sum[0];
        }
    }
}

impl OperatorKernel for Dense {
    fn shape(&self) -> (usize, usize) {
        (self.rows.len(), self.ncols)
    }
    fn scratch_columns<const K: usize>(&self) -> StackReq {
        StackReq::new::<[f64; K]>(1)
    }
    fn apply_columns<const K: usize>(
        &self,
        x: &[[f64; K]],
        y: &mut [[f64; K]],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        Self::fold(x, y, stack, |i, j| self.rows[i][j]);
        Ok(())
    }
    fn apply_adjoint_columns<const K: usize>(
        &self,
        x: &[[f64; K]],
        y: &mut [[f64; K]],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        Self::fold(x, y, stack, |j, i| self.rows[i][j]);
        Ok(())
    }
}

/// Column `c` of `width` interleaved ones.
fn column(data: &[f64], width: usize, c: usize) -> Vec<f64> {
    data.iter().skip(c).step_by(width).copied().collect()
}

/// `width` columns through `op`, on a buffer of exactly the scratch it states.
fn applied(op: &dyn Operator, x: &[f64], width: usize, adjoint: bool) -> Vec<f64> {
    let rows = if adjoint { op.ncols() } else { op.nrows() };
    let mut y = vec![f64::NAN; rows * width];
    let mut buffer = MemBuffer::new(op.scratch(width));
    let (x, out) = (Pack::new(x, width), PackMut::new(&mut y, width));
    let stack = MemStack::new(&mut buffer);
    match adjoint {
        true => op.apply_adjoint(x, out, stack),
        false => op.apply(x, out, stack),
    }
    .expect("apply");
    y
}

#[rstest]
fn a_kernel_applies_to_any_number_of_columns(
    #[values(false, true)] adjoint: bool,
    #[values((5, 3), (3, 5), (1, 1))] (nrows, ncols): (usize, usize),
) {
    let op = Dense::new(nrows, ncols);
    let rows = if adjoint { nrows } else { ncols };
    for width in (1..=20).chain([100]) {
        let x: Vec<f64> = (0..rows * width).map(|i| (i as f64).sin()).collect();
        let y = applied(&op, &x, width, adjoint);
        for c in 0..width {
            let alone = applied(&op, &column(&x, width, c), 1, adjoint);
            assert_eq!(column(&y, width, c), alone, "column {c} of {width}");
        }
    }
}

/// `Dense` is 5x3; the kernel never sees sides that do not fit it, at a width it takes in place or
/// one it is cut to.
#[rstest]
#[case::short_x((2, 1), (5, 1))]
#[case::long_x((4, 1), (5, 1))]
#[case::short_y((3, 1), (4, 1))]
#[case::long_y((3, 1), (6, 1))]
#[case::short_x_in_packs((2, 9), (5, 9))]
#[case::long_y_in_packs((3, 9), (6, 9))]
#[case::two_widths((3, 2), (5, 1))]
fn sides_that_do_not_fit_are_refused(
    #[case] (rows_in, width_in): (usize, usize),
    #[case] (rows_out, width_out): (usize, usize),
) {
    let refused = |result| {
        assert!(matches!(result, Err(SolveError::InvalidInput { .. })));
    };
    let (x, mut y) = (
        vec![1.0; rows_in * width_in],
        vec![0.0; rows_out * width_out],
    );
    let (forward, adjoint) = (Dense::new(5, 3), Dense::new(3, 5));
    let mut buffer = MemBuffer::new(forward.scratch(width_in));
    let x = || Pack::new(&x, width_in);
    let stack = MemStack::new(&mut buffer);
    refused(forward.apply(x(), PackMut::new(&mut y, width_out), stack));
    refused(adjoint.apply_adjoint(x(), PackMut::new(&mut y, width_out), stack));
}
