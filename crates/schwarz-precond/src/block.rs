//! PROTOTYPE(#660): block applies, `K` columns at once, row-major (`x[i][c]` is column `c`'s entry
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

/// PROTOTYPE(#660) test aid: panics unless `op`'s block applies of `k` columns, both sides, give
/// each column the bits of its own apply. The columns span 2⁻⁶⁰…2⁶⁰ in magnitude, one is zero.
pub fn assert_columns_alone(op: &dyn crate::Operator, k: usize) {
    use dyn_stack::MemBuffer;
    let value = |c: usize, i: usize| -> f64 {
        if c == 1 {
            return 0.0;
        }
        let mut z = (c * 1_000_003 + i) as u64 ^ 0x9E37_79B9_7F4A_7C15;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let unit = (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
        unit * 2f64.powi(((c as i32 * 37) % 121) - 60)
    };
    for adjoint in [false, true] {
        let (n_in, n_out) = if adjoint {
            (op.nrows(), op.ncols())
        } else {
            (op.ncols(), op.nrows())
        };
        let x: Vec<f64> = (0..n_in * k).map(|at| value(at % k, at / k)).collect();
        let mut y = vec![f64::NAN; n_out * k];
        let mut buffer = MemBuffer::new(op.block_scratch(k));
        let stack = MemStack::new(&mut buffer);
        if adjoint {
            op.apply_adjoint_block_with(k, &x, &mut y, stack)
                .expect("block apply");
        } else {
            op.apply_block_with(k, &x, &mut y, stack)
                .expect("block apply");
        }
        let mut buffer = MemBuffer::new(op.scratch());
        for c in 0..k {
            let column: Vec<f64> = x.iter().skip(c).step_by(k).copied().collect();
            let mut alone = vec![f64::NAN; n_out];
            let stack = MemStack::new(&mut buffer);
            if adjoint {
                op.apply_adjoint_with(&column, &mut alone, stack)
                    .expect("apply");
            } else {
                op.apply_with(&column, &mut alone, stack).expect("apply");
            }
            for (i, a) in alone.iter().enumerate() {
                let b = y[i * k + c];
                assert!(
                    a.to_bits() == b.to_bits(),
                    "k = {k}, adjoint = {adjoint}, column {c}, entry {i}: block {b:e} vs alone {a:e}"
                );
            }
        }
    }
}
