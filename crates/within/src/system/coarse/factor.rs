//! The sparse LDLᵀ of `S₀`, bordered by the wide levels' rows, at unit diagonal.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::perm::PermRef;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, CholeskySymbolicParams, LdltRef, SymbolicCholesky,
    SymmetricOrdering,
};
use faer::sparse::{SparseColMat, SymbolicSparseColMat, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side};
use rayon::prelude::*;

use super::{offsets, CoarseDecline, WideRows};

/// A pivot of `S₀` at unit diagonal at most this is null and is dropped: it factors as `1/ε`, so its
/// inverse and its column of `L` sit at rounding and the solve is a reflexive generalized inverse
/// of `S₀`, `X S₀ X = X`. Combinations of gauges `e` absorbs (the anchor's whole
/// intercept; per link row, the rotation `a + b·z` vanishing there) pivot at rounding, where a tiny
/// pivot would amplify them. No per-level rule decides it: these
/// combinations span components. #607's value. Measured on the tests' 1500-component ring: at unit
/// diagonal its 1500 null eigenvalues are at most 5.3e-15, its smallest live one 5.1e-2.
/// With a wide level (the tests' 12- and 150-component panels), as many pivots drop as `S₀`
/// has null eigenvalues (at most 7e-15), and the live pivots stay at least 1.3e-3.
const NULL_PIVOT: f64 = 1e-10;

/// The LDLᵀ of `D S₀ D`, `D` scaling `S₀` to a unit diagonal.
pub(super) struct CoarseFactor {
    symbolic: SymbolicCholesky<u32>,
    l_values: Vec<f64>,
    scale: Vec<f64>,
}

/// `(column, row, value)` triplets by column then row, duplicates summed in input order, zero
/// sums dropped.
fn merged(mut triplets: Vec<(u32, u32, f64)>) -> Vec<(u32, u32, f64)> {
    triplets.par_sort_by_key(|e| (e.0, e.1));
    (triplets.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)))
        .filter_map(|run| {
            let v = run.iter().fold(0.0, |v, e| v + e.2);
            (v != 0.0).then_some((run[0].0, run[0].1, v))
        })
        .collect()
}

impl CoarseFactor {
    /// The LDLᵀ of the lower triplets `lower` over `coarse` columns, bordered by `border`'s rows,
    /// at unit diagonal, the border eliminated last; declines past `budget` factor values.
    pub(super) fn new(
        coarse: usize,
        mut lower: Vec<(u32, u32, f64)>,
        border: Option<&WideRows>,
        budget: usize,
    ) -> Result<Self, CoarseDecline> {
        let dim = coarse + border.map_or(0, WideRows::rank);
        lower.extend(border.into_iter().flat_map(|h| h.lower(coarse)));
        let lower = merged(lower);
        let mut diagonal = vec![0.0; dim];
        for &(c, r, v) in &lower {
            if c == r {
                diagonal[c as usize] = v;
            }
        }
        // Unit diagonal: null pivots then sit at rounding, far below any live mode.
        let scale: Vec<f64> = (diagonal.iter())
            .map(|&d| if d > 0.0 { d.sqrt().recip() } else { 1.0 })
            .collect();
        let lower: Vec<(u32, u32, f64)> = (lower.into_iter())
            .map(|(c, r, v)| (c, r, v * (scale[c as usize] * scale[r as usize])))
            .collect();
        let d_max = (lower.iter())
            .filter(|e| e.0 == e.1)
            .map(|e| e.2)
            .fold(0.0, f64::max);
        let col_ptr = (offsets(dim, lower.iter().map(|e| e.0 as usize)).into_iter())
            .map(|k| k as u32)
            .collect();
        let (row_idx, values) = lower.into_iter().map(|(_, r, v)| (r, v)).unzip();
        let pattern = SymbolicSparseColMat::new_checked(dim, dim, col_ptr, None, row_idx);
        let matrix = SparseColMat::new(pattern, values);
        // AMD, for fill alone. A long elimination path can compound a null pivot's rounding past
        // `NULL_PIVOT` until the factor overflows (a 1500-component ring with a wide level, one
        // labeling of it, in the tests): the solve's probe then declines `NotFinite` and the
        // one-level map stands. #607's panels and #614's factored so without a decline.
        let (fwd, inv) = elimination_order(matrix.symbolic(), coarse)?;
        let symbolic = factorize_symbolic_cholesky(
            matrix.symbolic(),
            Side::Lower,
            SymmetricOrdering::Custom(PermRef::new_checked(&fwd, &inv, dim)),
            CholeskySymbolicParams::default(),
        )
        .map_err(|_| CoarseDecline::OverBudget)?;
        if symbolic.len_val() > budget {
            return Err(CoarseDecline::OverBudget);
        }
        let signs = vec![1i8; dim];
        let regularization = LdltRegularization {
            dynamic_regularization_signs: Some(&signs),
            dynamic_regularization_delta: d_max / f64::EPSILON,
            dynamic_regularization_epsilon: NULL_PIVOT * d_max,
        };
        let mut l_values = vec![0.0; symbolic.len_val()];
        let mut mem = MemBuffer::new(
            symbolic.factorize_numeric_ldlt_scratch::<f64>(Par::Seq, Default::default()),
        );
        symbolic
            .factorize_numeric_ldlt(
                &mut l_values,
                matrix.as_ref(),
                Side::Lower,
                regularization,
                Par::Seq,
                MemStack::new(&mut mem),
                Default::default(),
            )
            .map_err(|_| CoarseDecline::NotFinite)?;
        if !l_values.iter().all(|v| v.is_finite()) {
            return Err(CoarseDecline::NotFinite);
        }
        Ok(Self {
            symbolic,
            l_values,
            scale,
        })
    }

    /// What [`solve`](Self::solve) takes from a stack.
    pub(super) fn scratch(&self) -> StackReq {
        let solve = self.symbolic.solve_in_place_scratch::<f64>(1, Par::Seq);
        StackReq::new::<f64>(self.scale.len()).and(solve)
    }

    /// `v ← X v`, `X` a reflexive generalized inverse of `S₀`: `S₀ X b = b` on its range; the
    /// border's rows ride along with a zero right-hand side.
    pub(super) fn solve(&self, v: &mut [f64], stack: &mut MemStack) {
        let (dim, m) = (self.scale.len(), v.len());
        let at = |k: usize| v.get(k).copied().unwrap_or(0.0) * self.scale[k];
        let (mut x, stack) = stack.make_with(dim, at);
        LdltRef::new(&self.symbolic, &self.l_values).solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut x, dim, 1),
            Par::Seq,
            stack,
        );
        for ((v, x), s) in v.iter_mut().zip(&x[..m]).zip(&self.scale) {
            *v = x * s;
        }
    }

    #[cfg(test)]
    pub(super) fn values(&self) -> &[f64] {
        &self.l_values
    }
}

/// AMD over the first `coarse` rows, the border after them. Eliminated last, a wide level's rows
/// take its cancellation into their own pivots, where null modes surface at rounding (Björck 1996,
/// ch. 6, block angular problems).
fn elimination_order(
    pattern: SymbolicSparseColMatRef<'_, u32>,
    coarse: usize,
) -> Result<(Vec<u32>, Vec<u32>), CoarseDecline> {
    let dim = pattern.nrows();
    let (mut block_ptr, mut block_rows) = (vec![0u32], Vec::new());
    for c in 0..coarse {
        let rows = pattern.row_idx_of_col_raw(c).iter();
        block_rows.extend(rows.take_while(|&&r| (r as usize) < coarse));
        block_ptr.push(block_rows.len() as u32);
    }
    // AMD orders the pattern of `A + Aᵀ`: the lower block serves as is.
    let block = SymbolicSparseColMat::new_checked(coarse, coarse, block_ptr, None, block_rows);
    let (mut fwd, mut inv) = (vec![0u32; coarse], vec![0u32; coarse]);
    let mut mem = MemBuffer::new(amd::order_scratch::<u32>(coarse, block.compute_nnz()));
    amd::order(
        &mut fwd,
        &mut inv,
        block.as_ref(),
        amd::Control::default(),
        MemStack::new(&mut mem),
    )
    .map_err(|_| CoarseDecline::OverBudget)?;
    fwd.extend(coarse as u32..dim as u32);
    inv.extend(coarse as u32..dim as u32);
    Ok((fwd, inv))
}
