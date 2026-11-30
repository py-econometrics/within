use std::ops::Range;

use inflight::parallel::{Blocks, Count, Permutation, Pieces, Threads};

/// Rows per task of a gather, or per chunk of a grouping's count, at least. On the 3-FE panel
/// shuffled at 12 threads, a gather's time is flat from 2^12 to 2^18 (0.165–0.167 s at 40M rows,
/// 0.64–0.70 s at 160M). A grouping's chunks are a thread's share of the rows above 2^14 rows a
/// thread, so there it does not move the cut.
const ROW_GRAIN: usize = 1 << 14;
/// Keys up to which rows are placed by key in one pass. On 40M rows at 12 threads, one pass beats
/// two up to 2^16 keys, uniform or with 90% of rows on 2^14 keys (at 2^16: 0.043 s against 0.063,
/// and 0.026 against 0.063); at 2^17 uniform keys two passes win, 0.046 s against 0.061.
#[cfg_attr(not(test), allow(dead_code))] // Prototype #54: superseded by the spread rule; tests still cut at it.
const ONE_PASS_KEYS: usize = 1 << 16;
/// Keys up to which rows are placed in one pass at any spread, and up to which keys packed into
/// one range still are (prototype aai-institute/inflight#54, from its key-band micro at 40M rows,
/// 12 threads: two passes win at 2^16 uniform keys, 0.042 s against 0.049; one wins up to 2^18
/// with 90% of rows in one range, up to 2x).
const SPREAD_ONE_PASS_KEYS: usize = 1 << 15;
const PACKED_ONE_PASS_KEYS: usize = 1 << 18;
/// Every how many keys the spread is sampled, and the share of the sample in one range that counts
/// as packed.
const SPREAD_SAMPLE: usize = 64;
const PACKED_SHARE: f64 = 0.9;
/// Keys per range of a grouping in two passes: the first places rows by range, the second sorts
/// each range by key, its counts in cache. On the 3-FE panel shuffled, 2^14 groups 160M rows in
/// 0.21 s, against 0.23–0.27 s from 2^12 to 2^16 and 0.39 s at 2^18; at 40M rows, 2^12 to 2^16 take
/// 0.056–0.063 s.
const RANGE_BITS: u32 = 14;

/// Observation indices, 4 bytes each while every row fits `u32`.
#[derive(Clone, Debug)]
pub(crate) enum RowIndex {
    Narrow(Box<[u32]>),
    Wide(Box<[usize]>),
}

impl RowIndex {
    /// Rows grouped by key, ascending within each, and where each key's rows start.
    pub(crate) fn argsort(key: &[u32], n_keys: usize) -> (Vec<usize>, Self) {
        let mut offsets = vec![0; n_keys + 1];
        let rows = if u32::try_from(key.len().saturating_sub(1)).is_ok() {
            Self::Narrow(grouped(key, &mut offsets, |i| i as u32))
        } else {
            Self::Wide(grouped(key, &mut offsets, |i| i))
        };
        (offsets, rows)
    }

    /// [`argsort`](Self::argsort) of `key`, with each of `carried`'s columns in the grouped order:
    /// they ride with the rows through the first pass instead of being gathered after. Rows that
    /// fit `u32` past [`ONE_PASS_KEYS`] keys only; `None` otherwise. Each range is sorted by one
    /// task (prototype aai-institute/inflight#54: a range holding more than a thread's share does
    /// not split).
    pub(crate) fn argsort_carrying(
        key: &[u32],
        n_keys: usize,
        carried: [&[u32]; 2],
    ) -> Option<(Vec<usize>, Self, [Vec<u32>; 2])> {
        let n = key.len();
        if one_pass(key, n_keys) || u32::try_from(n).is_err() {
            return None;
        }
        let n_ranges = n_keys.div_ceil(1 << RANGE_BITS);
        let mut range_starts = vec![n; n_ranges + 1];
        let mut quads = vec![[0u32; 4]; n];
        let by_range = |&k: &u32| (k >> RANGE_BITS) as usize;
        let quad = |i: usize, &k: &u32| [k, i as u32, carried[0][i], carried[1][i]];
        let starts = &mut range_starts[..n_ranges];
        place_by_key::<u32, _, _>(ROW_GRAIN, key, by_range, quad, &mut quads, starts, 0);
        probe_mark!("grouping_pass1");
        let mut offsets = vec![0; n_keys + 1];
        offsets[n_keys] = n;
        let (mut rows, mut first, mut second) = (vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        let ranges = (
            Pieces::new(&quads[..], &range_starts),
            Pieces::new(&mut rows[..], &range_starts),
            (
                Pieces::new(&mut first[..], &range_starts),
                Pieces::new(&mut second[..], &range_starts),
            ),
            Blocks::new(&mut offsets[..n_keys], 1 << RANGE_BITS),
        );
        Threads::All.for_each_item(
            ranges,
            |r, (quads, rows, (first, second), (lo, offsets))| {
                let mut next = vec![0u32; offsets.len() + 1];
                quads.iter().for_each(|q| next[q[0] as usize - lo + 1] += 1);
                for k in 0..offsets.len() {
                    next[k + 1] += next[k];
                    offsets[k] = range_starts[r] + next[k] as usize;
                }
                for q in quads {
                    let at = &mut next[q[0] as usize - lo];
                    let p = *at as usize;
                    (rows[p], first[p], second[p]) = (q[1], q[2], q[3]);
                    *at += 1;
                }
            },
        );
        probe_mark!("grouping_pass2");
        Some((
            offsets,
            Self::Narrow(rows.into_boxed_slice()),
            [first, second],
        ))
    }

    /// The key of each position of rows grouped by key: `k` across `offsets[k]..offsets[k + 1]`.
    pub(crate) fn keys_in_order(offsets: &[usize]) -> Vec<u32> {
        let mut keys = vec![0u32; offsets.last().copied().unwrap_or(0)];
        Threads::All.for_each_chunk(&mut keys[..], ROW_GRAIN, |start, chunk| {
            // The key holding `start`: the last whose segment starts at or before it.
            let mut k = offsets.partition_point(|&o| o <= start) - 1;
            for (i, key) in (start..).zip(chunk) {
                while offsets[k + 1] <= i {
                    k += 1;
                }
                *key = k as u32;
            }
        });
        keys
    }

    #[inline(always)]
    pub(crate) fn for_each(&self, positions: Range<usize>, f: impl FnMut(usize)) {
        match self {
            Self::Narrow(rows) => rows[positions].iter().map(|&r| r as usize).for_each(f),
            Self::Wide(rows) => rows[positions].iter().copied().for_each(f),
        }
    }

    /// `out[k] = col[self[k]]`.
    pub(crate) fn gather<T: Copy + Default + Send + Sync>(&self, col: &[T]) -> Vec<T> {
        match self {
            Self::Narrow(rows) => gather(col, rows, |k| k as usize),
            Self::Wide(rows) => gather(col, rows, |k| k),
        }
    }

    /// `out[self[k]] = v[k]`, the inverse of [`gather`](Self::gather).
    #[cfg_attr(not(test), allow(dead_code))] // Prototype #54: the c6 two-pass scatter, kept to compare.
    pub(crate) fn scatter(&self, v: &[f64]) -> Vec<f64> {
        match self {
            Self::Narrow(rows) => scatter(v, rows, |k| k as usize),
            Self::Wide(rows) => scatter(v, rows, |k| k),
        }
    }
}

/// The internal row order as a permutation checked once, so solves scatter through it in parallel
/// (prototype aai-institute/inflight#54).
#[derive(Clone, Debug)]
pub(crate) enum Permuted {
    Narrow(Permutation<u32>),
    Wide(Permutation<usize>),
}

impl RowIndex {
    /// The rows as a permutation: grouped rows hold each row once.
    pub(crate) fn into_permutation(self) -> Permuted {
        #[cfg(feature = "probe54-assumed")]
        {
            match self {
                Self::Narrow(rows) => Permuted::Narrow(Permutation::assumed_for_prototype(rows)),
                Self::Wide(rows) => Permuted::Wide(Permutation::assumed_for_prototype(rows)),
            }
        }
        #[cfg(not(feature = "probe54-assumed"))]
        {
            let checked = "grouped rows hold each row once";
            match self {
                Self::Narrow(rows) => {
                    Permuted::Narrow(Permutation::new(rows, Threads::All).expect(checked))
                }
                Self::Wide(rows) => {
                    Permuted::Wide(Permutation::new(rows, Threads::All).expect(checked))
                }
            }
        }
    }
}

impl Permuted {
    /// `out[k] = col[self[k]]`.
    pub(crate) fn gather<T: Copy + Default + Send + Sync>(&self, col: &[T]) -> Vec<T> {
        match self {
            Self::Narrow(p) => gather(col, p.image(), |k| k as usize),
            Self::Wide(p) => gather(col, p.image(), |k| k),
        }
    }

    /// `out[self[k]] = v[k]`, the inverse of [`gather`](Self::gather).
    pub(crate) fn scatter(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; v.len()];
        match self {
            Self::Narrow(p) => p.scatter(Threads::All, v, &mut out),
            Self::Wide(p) => p.scatter(Threads::All, v, &mut out),
        }
        out
    }
}

/// Each row's index grouped by key, stable, and `offsets[k]` where key `k`'s rows start. Up to
/// [`ONE_PASS_KEYS`], rows are placed by key at once; past it, first by range of keys, with their
/// keys, then each range by key on its own.
/// Rows indexed by `I` are counted in `I` too: `u32` while every row fits it.
fn grouped<I: Count>(
    key: &[u32],
    offsets: &mut [usize],
    index: impl Fn(usize) -> I + Sync,
) -> Box<[I]> {
    let (n, n_keys) = (key.len(), offsets.len() - 1);
    let mut rows = vec![I::default(); n];
    offsets[n_keys] = n;
    if one_pass(key, n_keys) {
        let by_key = |&k: &u32| k as usize;
        let (offsets, entry) = (&mut offsets[..n_keys], |i, _: &u32| index(i));
        // A chunk of at least as many rows as keys holds its row of counts in 8 B/obs at most.
        place_by_key::<I, _, _>(
            ROW_GRAIN.max(n_keys),
            key,
            by_key,
            entry,
            &mut rows,
            offsets,
            0,
        );
        return rows.into_boxed_slice();
    }
    let n_ranges = n_keys.div_ceil(1 << RANGE_BITS);
    let mut range_starts = vec![n; n_ranges + 1];
    let mut pairs = vec![(0u32, I::default()); n];
    let by_range = |&k: &u32| (k >> RANGE_BITS) as usize;
    let pair = |i, &k: &u32| (k, index(i));
    let starts = &mut range_starts[..n_ranges];
    place_by_key::<I, _, _>(ROW_GRAIN, key, by_range, pair, &mut pairs, starts, 0);
    probe_mark!("grouping_pass1");
    let ranges = (
        Pieces::new(&pairs[..], &range_starts),
        Pieces::new(&mut rows[..], &range_starts),
        Blocks::new(&mut offsets[..n_keys], 1 << RANGE_BITS),
    );
    // A range of more than a thread's share of the rows, as many keys hold, splits across threads.
    let share = n.div_ceil(Threads::All.tasks());
    Threads::All.for_each_item(ranges, |r, (pairs, rows, (first, offsets))| {
        let by_key = |&(k, _): &(u32, I)| k as usize - first;
        let row = |_, &(_, i): &(u32, I)| i;
        place_by_key::<I, _, _>(share, pairs, by_key, row, rows, offsets, range_starts[r]);
    });
    probe_mark!("grouping_pass2");
    rows.into_boxed_slice()
}

/// Whether rows are placed by key at once: few keys, or keys mostly in one range.
fn one_pass(key: &[u32], n_keys: usize) -> bool {
    if n_keys <= SPREAD_ONE_PASS_KEYS {
        return true;
    }
    if n_keys > PACKED_ONE_PASS_KEYS {
        return false;
    }
    let mut ranges = vec![0usize; n_keys.div_ceil(1 << RANGE_BITS)];
    key.iter()
        .step_by(SPREAD_SAMPLE)
        .for_each(|&k| ranges[(k >> RANGE_BITS) as usize] += 1);
    let sampled = key.len().div_ceil(SPREAD_SAMPLE);
    ranges
        .iter()
        .max()
        .is_some_and(|&m| m as f64 >= PACKED_SHARE * sampled as f64)
}

/// `out` holds `entry(i, item)` of each item, grouped by `key(item)` in input order, and
/// `offsets[k]` is where key `k`'s entries start, after `base`, one offset a key; in chunks of at
/// least `grain` items.
fn place_by_key<C: Count, T: Sync, O: Send>(
    grain: usize,
    items: &[T],
    key: impl Fn(&T) -> usize + Sync,
    entry: impl Fn(usize, &T) -> O + Sync,
    out: &mut [O],
    offsets: &mut [usize],
    base: usize,
) {
    let places = Threads::All.places(items, grain, offsets.len(), |_, items, counts: &mut [C]| {
        items.iter().for_each(|item| counts[key(item)] += C::ONE);
    });
    for (o, p) in offsets.iter_mut().zip(places.offsets()) {
        *o = base + p;
    }
    places.place(items, out, |start, items, slots| {
        for (i, item) in (start..).zip(items) {
            slots.push(key(item), entry(i, item));
        }
    });
}

fn gather<T: Copy + Default + Send + Sync, I: Copy + Sync>(
    col: &[T],
    rows: &[I],
    row: impl Fn(I) -> usize + Sync,
) -> Vec<T> {
    // Zeroed by calloc, so the fill touches each page first.
    let mut out = vec![T::default(); rows.len()];
    Threads::All.for_each_chunk((&mut out[..], rows), ROW_GRAIN, |_, (out, rows)| {
        for (o, &k) in out.iter_mut().zip(rows) {
            *o = col[row(k)];
        }
    });
    out
}

/// Output slots per range of a scatter: each range is one task's to write.
#[cfg_attr(not(test), allow(dead_code))]
const SCATTER_RANGE_BITS: u32 = 16;

/// `out[row(rows[k])] = v[k]` in two passes: each value placed with its row by the range its row
/// falls in, then each range of the output written by its own task from its values.
#[cfg_attr(not(test), allow(dead_code))]
fn scatter<I: Count>(v: &[f64], rows: &[I], row: impl Fn(I) -> usize + Sync) -> Vec<f64> {
    let n = v.len();
    let n_ranges = n.div_ceil(1 << SCATTER_RANGE_BITS).max(1);
    let mut starts = vec![n; n_ranges + 1];
    let mut pairs = vec![(I::default(), 0.0); n];
    let by_range = |&k: &I| row(k) >> SCATTER_RANGE_BITS;
    let pair = |i: usize, &k: &I| (k, v[i]);
    let ranges = &mut starts[..n_ranges];
    place_by_key::<I, _, _>(ROW_GRAIN, rows, by_range, pair, &mut pairs, ranges, 0);
    let mut out = vec![0.0; n];
    let ranges = (
        Pieces::new(&pairs[..], &starts),
        Blocks::new(&mut out[..], 1 << SCATTER_RANGE_BITS),
    );
    Threads::All.for_each_item(ranges, |_, (pairs, (first, out))| {
        for &(k, x) in pairs {
            out[row(k) - first] = x;
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use inflight::parallel::testing::in_pool;

    use super::*;

    fn rows(index: &RowIndex, n: usize) -> Vec<usize> {
        let mut rows = Vec::new();
        index.for_each(0..n, |r| rows.push(r));
        rows
    }

    #[test]
    fn wide_rows_read_as_narrow_rows() {
        let key = [2u32, 0, 1, 0, 2, 1, 1];
        let mut offsets = vec![0; 4];
        let narrow = RowIndex::Narrow(grouped(&key, &mut offsets, |i| i as u32));
        let wide = RowIndex::Wide(grouped(&key, &mut offsets, |i| i));
        let col = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0];
        let read = |index: &RowIndex| {
            let mut some = Vec::new();
            index.for_each(2..6, |r| some.push(r));
            let gathered = index.gather(&col);
            (
                some,
                rows(index, key.len()),
                index.scatter(&gathered),
                gathered,
            )
        };
        assert_eq!(read(&wide), read(&narrow));
        assert_eq!(read(&narrow).2, col);
    }

    /// A stable sort by key on pools of each size: placed by key at once up to
    /// [`ONE_PASS_KEYS`] and past it by range then key, keys spread or packed into one range, rows
    /// indexed by `u32` or `usize`.
    #[rstest::rstest]
    fn rows_grouped_by_key_are_a_stable_sort_on_any_pool(
        #[values(ONE_PASS_KEYS, ONE_PASS_KEYS + 1)] n_keys: usize,
        #[values(false, true)] packed: bool,
    ) {
        let n = 300_000;
        let key: Vec<u32> = (0..n)
            .map(|i| match packed && i % 10 != 0 {
                true => (i * 7_919) % n_keys.min(1 << RANGE_BITS),
                false => (i * 7_919 + i / 3) % n_keys,
            } as u32)
            .collect();
        let mut sorted: Vec<usize> = (0..n).collect();
        sorted.sort_by_key(|&i| key[i]);
        let mut offsets = vec![0; n_keys + 1];
        let wide = grouped(&key, &mut offsets, |i| i);
        assert_eq!(*wide, *sorted);
        let mut counted = vec![0; n_keys + 1];
        key.iter().for_each(|&k| counted[k as usize + 1] += 1);
        (1..=n_keys).for_each(|k| counted[k] += counted[k - 1]);
        assert_eq!(offsets, counted);
        for pool in [1, 2, 3, 8] {
            let (offsets, index) = in_pool(pool, || RowIndex::argsort(&key, n_keys));
            assert_eq!(rows(&index, n), sorted, "{pool} threads");
            for (k, w) in offsets.windows(2).enumerate() {
                assert!(sorted[w[0]..w[1]].iter().all(|&i| key[i] as usize == k));
            }
            assert_eq!(offsets[n_keys], n);
        }
    }
    /// Columns carried through the grouping are the gathered ones, rows and offsets as
    /// [`RowIndex::argsort`]'s, on pools of each size.
    #[test]
    fn carried_columns_are_the_gathered_ones_on_any_pool() {
        let (n, n_keys) = (300_000, ONE_PASS_KEYS + 1);
        let key: Vec<u32> = (0..n)
            .map(|i| ((i * 7_919 + i / 3) % n_keys) as u32)
            .collect();
        let a: Vec<u32> = (0..n).map(|i| ((i * 31) % 97) as u32).collect();
        let b: Vec<u32> = (0..n).map(|i| ((i * 17) % 1_000) as u32).collect();
        let (offsets, index) = RowIndex::argsort(&key, n_keys);
        let want = (offsets, rows(&index, n), index.gather(&a), index.gather(&b));
        for pool in [1, 2, 3, 8] {
            let (offsets, index, [ca, cb]) = in_pool(pool, || {
                RowIndex::argsort_carrying(&key, n_keys, [&a, &b]).expect("past one pass")
            });
            assert_eq!((offsets, rows(&index, n), ca, cb), want, "{pool} threads");
        }
    }

    /// A scatter over many ranges inverts the gather, on pools of each size.
    #[test]
    fn a_scatter_over_many_ranges_inverts_the_gather_on_any_pool() {
        let (n, n_keys) = (300_000, ONE_PASS_KEYS + 1);
        let key: Vec<u32> = (0..n)
            .map(|i| ((i * 7_919 + i / 3) % n_keys) as u32)
            .collect();
        let col: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 - 7.0).collect();
        let (_, index) = RowIndex::argsort(&key, n_keys);
        let gathered = index.gather(&col);
        for pool in [1, 2, 3, 8] {
            let back = in_pool(pool, || index.scatter(&gathered));
            assert_eq!(back, col, "{pool} threads");
        }
    }

    /// Key-band micro for the factory prototype (aai-institute/inflight#54): grouping 40M rows by
    /// 2^15–2^20 keys, uniform, 90% on one range, or all in one range; the median of 5 runs of the
    /// path the code picks, one JSON line each to `$PROBE_OUT` labelled `$PROBE_LABEL`.
    #[cfg(feature = "probe")]
    #[test]
    #[ignore]
    fn probe_54_key_band() {
        use std::io::Write as _;
        let n = 40_000_000usize;
        let label = std::env::var("PROBE_LABEL").unwrap_or_else(|_| "run".into());
        let mix = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20;
        let range = 1usize << RANGE_BITS;
        for bits in [15u32, 16, 17, 18, 20] {
            let n_keys = 1usize << bits;
            for spread in ["uniform", "packed90", "one_range"] {
                let key: Vec<u32> = (0..n)
                    .map(|i| {
                        let h = mix(i) as usize;
                        (match spread {
                            "uniform" => h % n_keys,
                            "packed90" if i % 10 != 0 => h % range,
                            "packed90" => h % n_keys,
                            _ => n_keys - range + h % range,
                        }) as u32
                    })
                    .collect();
                let mut secs = Vec::new();
                let mut sum = 0u64;
                for _ in 0..5 {
                    let t0 = std::time::Instant::now();
                    let (offsets, index) = RowIndex::argsort(&key, n_keys);
                    secs.push(t0.elapsed().as_secs_f64());
                    sum = offsets[n_keys / 2] as u64;
                    index.for_each(0..n, |r| sum = sum.wrapping_mul(31).wrapping_add(r as u64));
                }
                secs.sort_by(f64::total_cmp);
                let line = format!(
                    "{{\"label\":\"{label}\",\"keys_log2\":{bits},\"spread\":\"{spread}\",\"secs\":[{:.5},{:.5},{:.5}],\"checksum\":\"{sum:016x}\"}}",
                    secs[2], secs[0], secs[4]
                );
                eprintln!("{line}");
                if let Ok(out) = std::env::var("PROBE_OUT") {
                    let mut f = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(out)
                        .unwrap();
                    writeln!(f, "{line}").unwrap();
                }
            }
        }
    }
}
