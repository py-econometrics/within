//! Thread-count independence: the same solve returns the same bits in any pool.

use crate::{Pack, PackMut};
use rstest::rstest;

use super::super::*;
use crate::lsmr::fixtures::{lsmr, DiagOp};
use crate::{Operator, SolveError};
use inflight::parallel::testing::assert_pool_independent;

/// `A x` with `y[i] = x[i mod n] + ½ x[(7i + 3) mod n]`: large enough that every reduction splits.
struct Wrapped {
    m: usize,
    n: usize,
}

impl Wrapped {
    fn cols(&self, i: usize) -> (usize, usize) {
        (i % self.n, (7 * i + 3) % self.n)
    }
}

impl Operator for Wrapped {
    fn nrows(&self) -> usize {
        self.m
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn scratch(&self, width: usize) -> crate::StackReq {
        Pack::by_column_scratch(width, self.ncols(), self.nrows(), crate::StackReq::EMPTY)
    }
    fn apply_with(&self, x: Pack, y: PackMut, stack: &mut MemStack) -> Result<(), SolveError> {
        x.by_column(y, stack, |x, y, _| {
            for (i, yi) in y.iter_mut().enumerate() {
                let (a, b) = self.cols(i);
                *yi = x[a] + 0.5 * x[b];
            }
            Ok(())
        })
    }
    fn apply_adjoint_with(
        &self,
        u: Pack,
        x: PackMut,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        u.by_column(x, stack, |u, x, _| {
            x.fill(0.0);
            for (i, &ui) in u.iter().enumerate() {
                let (a, b) = self.cols(i);
                x[a] += ui;
                x[b] += 0.5 * ui;
            }
            Ok(())
        })
    }
}

fn spread(len: usize, scale: f64) -> Vec<f64> {
    (0..len)
        .map(|i| ((i as u64 * 2_654_435_761) % 1_000) as f64 * scale / 1_000.0 - 0.5 * scale)
        .collect()
}

/// Everything a caller can read off a result, as bits.
fn fingerprint(r: &LsmrResult) -> (Vec<u64>, usize, u64, u64, LsmrStopReason) {
    (
        r.x.iter().map(|v| v.to_bits()).collect(),
        r.iterations,
        r.residual_norm.to_bits(),
        r.normal_eq_residual.to_bits(),
        r.stop_reason,
    )
}

/// `n` past `LSMR_SUM_PAR_THRESHOLD`, so column-length reductions also run across threads.
fn wrapped() -> Wrapped {
    Wrapped {
        m: 300_000,
        n: 80_000,
    }
}

#[rstest]
fn lsmr_returns_the_same_bits_at_any_thread_count(
    #[values(None, Some(4))] local_size: Option<usize>,
) {
    let op = wrapped();
    let b = spread(op.m, 1.0);
    assert_pool_independent(|| fingerprint(&lsmr(&op, &b, 1e-14, 40, local_size).expect("lsmr")));
}

#[rstest]
fn mlsmr_returns_the_same_bits_at_any_thread_count(
    #[values(None, Some(4))] local_size: Option<usize>,
) {
    let op = wrapped();
    let b = spread(op.m, 1.0);
    // Entries over three decades, so `⟨v, M⁻¹p̃⟩` is not a rescaled norm.
    let m = DiagOp(
        spread(op.n, 1.0)
            .iter()
            .map(|v| 10f64.powf(3.0 * (v + 0.5)))
            .collect(),
    );
    let options = MlsmrOptions {
        local_size,
        ..MlsmrOptions::default()
    };
    assert_pool_independent(|| {
        fingerprint(&mlsmr(&op, &b, &m, 1e-14, 40, None, options).expect("mlsmr"))
    });
}
