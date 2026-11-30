use std::ops::Range;

use inflight::parallel::{ListedIndex, Permutation, Threads};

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

    /// [`argsort`](Self::argsort), with each of `columns` in the grouped order: up to three ride
    /// through the grouping's passes, the rest are gathered after.
    pub(crate) fn argsort_carrying(
        key: &[u32],
        n_keys: usize,
        columns: &[&[u32]],
    ) -> (Vec<usize>, Self, Vec<Vec<u32>>) {
        match u32::try_from(key.len().saturating_sub(1)) {
            Ok(_) => carrying(key, n_keys, columns, Self::Narrow),
            Err(_) => carrying(key, n_keys, columns, Self::Wide),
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

/// The grouping of `key` carrying as many of `columns` as fit its entries, the rest gathered.
fn carrying<I: ListedIndex>(
    key: &[u32],
    n_keys: usize,
    columns: &[&[u32]],
    rows: impl Fn(Permutation<I>) -> RowIndex,
) -> (Vec<usize>, RowIndex, Vec<Vec<u32>>) {
    let (offsets, order, mut carried) = match columns {
        [] => carry::<I, 0>(key, n_keys, []),
        [a] => carry(key, n_keys, [a]),
        [a, b] => carry(key, n_keys, [a, b]),
        [a, b, c, ..] => carry(key, n_keys, [a, b, c]),
    };
    let rest = columns.iter().skip(carried.len());
    carried.extend(rest.map(|column| order.gather(Threads::All, column)));
    (offsets, rows(order), carried)
}

fn carry<I: ListedIndex, const N: usize>(
    key: &[u32],
    n_keys: usize,
    columns: [&[u32]; N],
) -> (Vec<usize>, Permutation<I>, Vec<Vec<u32>>) {
    let (offsets, order, carried) = Threads::All.group_by_key_carrying(key, n_keys, columns);
    (offsets, order, carried.into())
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

    /// Rows grouped by key are a stable sort, and every column, carried or gathered, comes out in
    /// their order; a scatter inverts the gather; the same on any pool.
    #[rstest::rstest]
    fn columns_come_out_in_the_grouped_order_on_any_pool(
        #[values(1_000, 70_001)] n_keys: usize,
        #[values(0, 2, 4)] n_columns: usize,
    ) {
        let n = 100_000;
        let key: Vec<u32> = (0..n)
            .map(|i| ((i * 7_919 + i / 3) % n_keys) as u32)
            .collect();
        let columns: Vec<Vec<u32>> = (0..n_columns)
            .map(|c| (0..n).map(|i| ((i * (31 + c)) % 97) as u32).collect())
            .collect();
        let columns: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
        let mut sorted: Vec<usize> = (0..n).collect();
        sorted.sort_by_key(|&i| key[i]);
        let (_, index, carried) = assert_pool_independent(|| {
            let (offsets, index, carried) = RowIndex::argsort_carrying(&key, n_keys, &columns);
            (offsets, rows(&index, n), carried)
        });
        assert_eq!(index, sorted);
        for (column, carried) in columns.iter().zip(&carried) {
            let gathered: Vec<u32> = sorted.iter().map(|&i| column[i]).collect();
            assert_eq!(*carried, gathered);
        }
        assert_eq!(carried.len(), n_columns);
        let (_, index) = RowIndex::argsort(&key, n_keys);
        let col: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 - 7.0).collect();
        let back = assert_pool_independent(|| {
            let back = index.scatter(&index.gather(&col));
            back.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        });
        assert_eq!(back, col.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }
}
