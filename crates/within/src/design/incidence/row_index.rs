use std::ops::Range;

use inflight::parallel::{Permutation, Threads};

/// Rows grouped by key, as inflight's grouping orders them: each position's observation index, 4
/// bytes each while every row fits `u32`.
#[derive(Clone, Debug)]
pub(crate) enum RowIndex {
    Narrow(Permutation<u32>),
    Wide(Permutation<usize>),
}

impl RowIndex {
    /// Rows grouped by key, ascending within each, and where each key's rows start.
    pub(crate) fn argsort(key: &[u32], n_keys: usize) -> (Vec<usize>, Self) {
        let (offsets, rows, _) = Self::argsort_carrying(key, n_keys, &[]);
        (offsets, rows)
    }

    /// [`argsort`](Self::argsort), with each of `columns` in the grouped order, as inflight's
    /// grouping carries or gathers them.
    pub(crate) fn argsort_carrying(
        key: &[u32],
        n_keys: usize,
        columns: &[&[u32]],
    ) -> (Vec<usize>, Self, Vec<Vec<u32>>) {
        let all = Threads::All;
        match u32::try_from(key.len().saturating_sub(1)) {
            Ok(_) => {
                let (offsets, rows, carried) = all.group_by_key_carrying(key, n_keys, columns);
                (offsets, Self::Narrow(rows), carried)
            }
            Err(_) => {
                let (offsets, rows, carried) = all.group_by_key_carrying(key, n_keys, columns);
                (offsets, Self::Wide(rows), carried)
            }
        }
    }

    #[inline(always)]
    pub(crate) fn for_each(&self, positions: Range<usize>, f: impl FnMut(usize)) {
        match self {
            Self::Narrow(rows) => rows.image()[positions]
                .iter()
                .map(|&r| r as usize)
                .for_each(f),
            Self::Wide(rows) => rows.image()[positions].iter().copied().for_each(f),
        }
    }

    /// `out[k] = col[self[k]]`.
    pub(crate) fn gather<T: Copy + Send + Sync>(&self, col: &[T]) -> Vec<T> {
        match self {
            Self::Narrow(rows) => rows.gather(Threads::All, col),
            Self::Wide(rows) => rows.gather(Threads::All, col),
        }
    }

    /// `out[self[k]] = v[k]`, the inverse of [`gather`](Self::gather).
    pub(crate) fn scatter(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        match self {
            Self::Narrow(rows) => rows.scatter(Threads::All, v, &mut out),
            Self::Wide(rows) => rows.scatter(Threads::All, v, &mut out),
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use inflight::parallel::testing::assert_pool_independent;

    use super::*;

    fn rows(index: &RowIndex, n: usize) -> Vec<usize> {
        let mut rows = Vec::new();
        index.for_each(0..n, |r| rows.push(r));
        rows
    }

    /// Rows indexed by `usize` read as rows indexed by `u32`: the same order, columns, gathers and
    /// scatters; and every column comes out in the grouped order, on any pool.
    #[test]
    fn wide_rows_read_as_narrow_rows_on_any_pool() {
        let n = 100_000;
        let n_keys = 70_001;
        let key: Vec<u32> = (0..n)
            .map(|i| ((i * 7_919 + i / 3) % n_keys) as u32)
            .collect();
        let columns: Vec<Vec<u32>> = (0..3)
            .map(|c| (0..n).map(|i| ((i * (31 + c)) % 97) as u32).collect())
            .collect();
        let columns: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
        let (offsets, narrow, carried) = RowIndex::argsort_carrying(&key, n_keys, &columns);
        let (_, wide, _) = Threads::All.group_by_key_carrying(&key, n_keys, &columns);
        let wide = RowIndex::Wide(wide);
        let col: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 - 7.0).collect();
        let read = |index: &RowIndex| {
            let gathered = index.gather(&col);
            let back = index.scatter(&gathered);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            (rows(index, n), bits(&gathered), bits(&back))
        };
        let narrow_read = assert_pool_independent(|| read(&narrow));
        assert_eq!(read(&wide), narrow_read);
        let sorted = narrow_read.0;
        assert!(sorted
            .windows(2)
            .all(|w| (key[w[0]], w[0]) < (key[w[1]], w[1])));
        assert_eq!(offsets[n_keys], n);
        for (column, carried) in columns.iter().zip(&carried) {
            assert!(sorted.iter().zip(carried).all(|(&i, &c)| column[i] == c));
        }
    }
}
