//! Block applies, `K` columns at once, row-major (`x[i][c]` is column `c`'s entry
//! `i`), each column's bits as its own apply gives them.

use dyn_stack::{MemStack, StackReq};

use crate::error::SolveError;

/// Runs `$body` with `const $K: usize` set to `$k` for `$k` in `1..=8`, else `$other`.
#[macro_export]
macro_rules! with_width {
    ($k:expr, $K:ident => $body:expr, else => $other:expr) => {
        match $k {
            1 => {
                const $K: usize = 1;
                $body
            }
            2 => {
                const $K: usize = 2;
                $body
            }
            3 => {
                const $K: usize = 3;
                $body
            }
            4 => {
                const $K: usize = 4;
                $body
            }
            5 => {
                const $K: usize = 5;
                $body
            }
            6 => {
                const $K: usize = 6;
                $body
            }
            7 => {
                const $K: usize = 7;
                $body
            }
            8 => {
                const $K: usize = 8;
                $body
            }
            _ => $other,
        }
    };
}

/// The widest block [`with_width`] fuses.
pub const MAX_WIDTH: usize = 8;

/// What [`by_column`] takes beyond one apply's `scratch`: a column of each side.
pub fn by_column_scratch(scratch: StackReq, n_in: usize, n_out: usize) -> StackReq {
    scratch.and(StackReq::new::<f64>(n_in + n_out))
}

/// `apply` on each of `k` row-major columns of `x` into `y`, one at a time.
pub fn by_column(
    k: usize,
    x: &[f64],
    y: &mut [f64],
    stack: &mut MemStack,
    apply: impl Fn(&[f64], &mut [f64], &mut MemStack) -> Result<(), SolveError>,
) -> Result<(), SolveError> {
    let (n_in, n_out) = (x.len() / k, y.len() / k);
    let (mut column, stack) = stack.make_with(n_in, |_| 0.0);
    let (mut out, stack) = stack.make_with(n_out, |_| 0.0);
    for c in 0..k {
        column
            .iter_mut()
            .zip(x.iter().skip(c).step_by(k))
            .for_each(|(d, s)| *d = *s);
        apply(&column, &mut out, stack)?;
        y.iter_mut()
            .skip(c)
            .step_by(k)
            .zip(out.iter())
            .for_each(|(d, s)| *d = *s);
    }
    Ok(())
}

/// Test aid: panics unless `op`'s block applies of `k` columns, both sides, give
/// each column the bits of its own apply. The columns span 2⁻⁶⁰…2⁶⁰ in magnitude, one is zero.
pub fn assert_columns_alone(op: &dyn crate::Operator, k: usize) {
    let value = |c: usize, i: usize| match c {
        1 => 0.0,
        _ => {
            let unit = crate::lsmr::splitmix64_unit((c * 1_000_003 + i) as u64);
            unit * 2f64.powi(((c as i32 * 37) % 121) - 60)
        }
    };
    for adjoint in [false, true] {
        let (n_in, n_out) = match adjoint {
            true => (op.nrows(), op.ncols()),
            false => (op.ncols(), op.nrows()),
        };
        let x: Vec<f64> = (0..n_in * k).map(|at| value(at % k, at / k)).collect();
        let (mut block, mut alone) = (vec![f64::NAN; n_out * k], vec![f64::NAN; n_out * k]);
        let by_column_scratch = by_column_scratch(op.scratch(), n_in, n_out);
        let mut buffer = dyn_stack::MemBuffer::new(op.block_scratch(k).or(by_column_scratch));
        let stack = MemStack::new(&mut buffer);
        match adjoint {
            true => {
                op.apply_adjoint_block_with(k, &x, &mut block, stack)
                    .expect("block apply");
                by_column(k, &x, &mut alone, stack, |x, y, s| {
                    op.apply_adjoint_with(x, y, s)
                })
            }
            false => {
                op.apply_block_with(k, &x, &mut block, stack)
                    .expect("block apply");
                by_column(k, &x, &mut alone, stack, |x, y, s| op.apply_with(x, y, s))
            }
        }
        .expect("apply");
        for (at, (b, a)) in block.iter().zip(&alone).enumerate() {
            assert!(
                a.to_bits() == b.to_bits(),
                "k = {k}, adjoint = {adjoint}, column {}, entry {}: block {b:e} vs alone {a:e}",
                at % k,
                at / k
            );
        }
    }
}
