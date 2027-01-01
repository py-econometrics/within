use std::ops::Range;

use inflight::parallel::{Permutation, Threads};

/// Rows grouped by key, as inflight's grouping orders them: each position's observation index, 4
/// bytes each while every row fits `u32`.
#[derive(Clone, Debug)]
pub(crate) enum RowIndex {
    Narrow(Permutation<u32>),
    Wide(Permutation<usize>),
}

/// `step` over `rows` of level `level`. The state is this loop's own: one shared between loops has
/// its address taken where one of them calls `step`, and then every loop keeps it in memory.
#[inline(always)]
pub(super) fn fold_rows<S>(
    rows: impl Iterator<Item = usize>,
    level: usize,
    mut state: S,
    step: &impl Fn(&mut S, usize, usize),
) -> S {
    for row in rows {
        step(&mut state, level, row);
    }
    state
}

impl RowIndex {
    /// Rows grouped by key, ascending within each, where each key's rows start, and each of
    /// `columns` in the grouped order, as inflight's grouping carries or gathers them.
    pub(crate) fn argsort(
        key: &[u32],
        n_keys: usize,
        columns: &[&[u32]],
    ) -> (Vec<usize>, Self, Vec<Vec<u32>>) {
        let all = Threads::All;
        match u32::try_from(key.len().saturating_sub(1)) {
            Ok(_) => {
                let (offsets, rows, grouped) = all.group_by_key_carrying(key, n_keys, columns);
                (offsets, Self::Narrow(rows), grouped)
            }
            Err(_) => {
                let (offsets, rows, grouped) = all.group_by_key_carrying(key, n_keys, columns);
                (offsets, Self::Wide(rows), grouped)
            }
        }
    }

    /// [`fold_rows`] over the rows at positions `at`.
    #[inline(always)]
    pub(super) fn fold<S>(
        &self,
        at: Range<usize>,
        level: usize,
        state: S,
        step: &impl Fn(&mut S, usize, usize),
    ) -> S {
        match self {
            Self::Narrow(rows) => {
                let rows = rows.image()[at].iter().map(|&row| row as usize);
                fold_rows(rows, level, state, step)
            }
            Self::Wide(rows) => fold_rows(rows.image()[at].iter().copied(), level, state, step),
        }
    }

    /// `f` on each of the rows at positions `at`.
    #[inline(always)]
    pub(crate) fn for_each<F: FnMut(usize)>(&self, at: Range<usize>, f: F) {
        self.fold(at, 0, f, &|f: &mut F, _, row| f(row));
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
        let push = |rows: &mut Vec<usize>, _, row| rows.push(row);
        index.fold(0..n, 0, Vec::new(), &push)
    }

    /// Rows indexed by `usize` read as rows indexed by `u32`: the same rows, gathers and
    /// scatters, on any pool, over rows enough to split across a pool at any grain up to 2^18.
    #[test]
    fn wide_rows_read_as_narrow_rows_on_any_pool() {
        let (n, n_keys) = (300_000, 1_009);
        let key: Vec<u32> = (0..n)
            .map(|i| ((i * 7_919 + i / 3) % n_keys) as u32)
            .collect();
        let (_, narrow, _) = RowIndex::argsort(&key, n_keys, &[]);
        let wide = RowIndex::Wide(Threads::All.group_by_key(&key, n_keys).1);
        let col: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 - 7.0).collect();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let read = |index: &RowIndex| {
            let gathered = index.gather(&col);
            (
                rows(index, n),
                bits(&gathered),
                bits(&index.scatter(&gathered)),
            )
        };
        let narrow_read = assert_pool_independent(|| read(&narrow));
        assert_eq!(assert_pool_independent(|| read(&wide)), narrow_read);
    }
}
