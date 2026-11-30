//! The coarse columns' image `U = A_r Z = (I − P_e) A_k Z`, fitted one level of `e` at a time with
//! the projection's own row-wise kernels, and the coarse space it determines: which columns are
//! live, `Z`, `S₀ = UᵀU` and its factor, `SZ = A_kᵀ U`, and the wide levels' `F`.

use std::ops::Range;

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use schwarz_precond::{MemBuffer, MemStack};

use super::factor::CoarseFactor;
use super::glue::Gauges;
use super::{
    place_by_key, CoarseDecline, CoarseSpace, TwoWay, WideCorrection, WideRows, ROW_GRAIN,
};
use crate::system::blocks::{rounding_slack, DynamicKept, SplitRows};
use crate::system::operator::Absorbed;
use crate::system::term::TermBlock;
use crate::system::{ReducedDesign, SplitDesign};

/// Row visits per parallel task of `SZ`, at least: fixed, so neither a task's output nor its
/// scratch (the entries one column touches) depends on the thread count. #607's value, unswept.
const SZ_TASK: usize = 1 << 16;

/// A coarse column is live when its energy past the fit exceeds this share of its energy before
/// it, summed over the levels of `e` (#607's value). Below it, `S₀`'s diagonal there is a rounded
/// remnant of what `e` absorbs, which the unit-diagonal factor would invert at its reciprocal; see
/// the test `a_nearly_absorbed_column_is_not_live`.
const NULL_ENERGY_SHARE: f64 = 1e-10;

/// Triplets `(column, row, value)`, a task's piece of a sparse matrix.
type Piece = Vec<(u32, u32, f64)>;

/// The coarse space over the columns of `gauges`, its wide levels bordering `S₀`; declines when no
/// column keeps more than [`NULL_ENERGY_SHARE`] of its energy past the fit, or when `S₀`'s factor
/// outgrows the observations.
///
/// Before the decline, each level keeps its moments and fit `β` (`2 t p` values for `t` touched
/// columns), which `S₀`'s cross blocks and `SZ` read again; each component's own block of `S₀` is
/// formed only after it, from a second pass over the level's rows.
pub(super) fn coarse_space(
    design: &ReducedDesign<'_>,
    gauges: Gauges<'_>,
) -> Result<CoarseSpace, CoarseDecline> {
    let split = &design.split;
    let lift = Lift {
        split,
        rows: split.dynamic(),
        gauges: &gauges,
        p: gauges.width(),
    };
    let (fits, energies): (Vec<LevelFit>, Vec<Vec<(f64, f64)>>) = (0..gauges.touched().len())
        .into_par_iter()
        .map(|level| lift.fit(level))
        .unzip();
    let live = Live::new(&energies, &gauges)?;
    drop(energies);
    let (lower, wide, wide_rows) = lift.coarse_matrix(&fits, &live);
    let r = wide.rank();
    let factor = CoarseFactor::new(live.count, lower, (r > 0).then_some(&wide), split.n_obs())?;
    let levels = ComponentLevels::new(&gauges);
    let sz = lift.projected_columns(&fits, &wide_rows, &live, &levels, &design.absorbed);
    let f = lift.wide_coupling(&wide, &design.absorbed);
    let n = split.unknowns().len();
    let space = CoarseSpace {
        z: gauges.into_basis(&live.of),
        sz: TwoWay::from_parts(n, live.count, sz),
        wide: (r > 0).then(|| WideCorrection {
            f: TwoWay::from_parts(n, r, f),
            rows: wide,
        }),
        factor,
    };
    // A finite factor can still overflow its solve where a pivot grew past rounding.
    let mut buffer = MemBuffer::new(space.scratch());
    let mut probe = vec![1.0; live.count];
    space.solve(&mut probe, MemStack::new(&mut buffer));
    match probe.iter().all(|v| v.is_finite()) {
        true => Ok(space),
        false => Err(CoarseDecline::NotFinite),
    }
}

/// Per component, the levels of `e` touching it, ascending.
struct ComponentLevels {
    levels: Vec<u32>,
    ptr: Vec<usize>,
}

impl ComponentLevels {
    fn new(gauges: &Gauges<'_>) -> Self {
        let n_comps = gauges.n_components();
        let pairs: Vec<(u32, u32)> = (gauges.touched().iter().enumerate())
            .flat_map(|(l, comps)| comps.iter().map(move |&c| (c, l as u32)))
            .collect();
        let (mut levels, mut ptr) = (vec![0u32; pairs.len()], vec![0; n_comps + 1]);
        let (key, entry) = (|e: &(u32, u32)| e.0 as usize, |_, e: &(u32, u32)| e.1);
        place_by_key(
            ROW_GRAIN,
            &pairs,
            key,
            entry,
            &mut levels,
            &mut ptr[..n_comps],
            0,
        );
        ptr[n_comps] = pairs.len();
        Self { levels, ptr }
    }

    /// Component `comp`'s levels.
    fn of(&self, comp: usize) -> &[u32] {
        &self.levels[self.ptr[comp]..self.ptr[comp + 1]]
    }
}

/// The coarse columns of a level touching components `comps`: every channel of each.
fn columns(comps: &[u32], p: usize) -> impl Iterator<Item = u32> + '_ {
    (comps.iter()).flat_map(move |&c| (0..p as u32).map(move |j| c * p as u32 + j))
}

/// One level of `e`'s share of `U` over the coarse columns its rows touch, in [`columns`] order.
struct LevelFit {
    /// Per column, `s = A_{e,l}ᵀ A_k Z`, `p` values.
    moments: Vec<f64>,
    /// Per column, its fit `β = G_l⁻¹ s`.
    beta: Vec<f64>,
}

/// The coarse columns whose energy past the fit exceeds [`NULL_ENERGY_SHARE`] of their energy
/// before it, renumbered: a column `e` absorbs on every level is a null of `S`, as `diag(S)`'s
/// absorbed columns are, and one it absorbs but for rounding is left to the one-level map.
struct Live {
    of: Vec<u32>,
    count: usize,
}

impl Live {
    /// From each level's column energies after and before the fit, in [`columns`] order.
    fn new(energies: &[Vec<(f64, f64)>], gauges: &Gauges<'_>) -> Result<Self, CoarseDecline> {
        let p = gauges.width();
        let mut energy = vec![0.0f64; gauges.n_components() * p];
        let mut pre = energy.clone();
        for (level, comps) in energies.iter().zip(gauges.touched()) {
            for (c, &(e, q)) in columns(comps, p).zip(level) {
                energy[c as usize] += e;
                pre[c as usize] += q;
            }
        }
        let mut count = 0u32;
        let of = (energy.iter().zip(&pre))
            .map(|(&e, &q)| match e > NULL_ENERGY_SHARE * q {
                true => {
                    count += 1;
                    count - 1
                }
                false => u32::MAX,
            })
            .collect();
        match count {
            0 => Err(CoarseDecline::NoLiveColumn),
            count => Ok(Self {
                of,
                count: count as usize,
            }),
        }
    }

    /// Coarse column `c`'s live index, if it has one.
    fn get(&self, c: u32) -> Option<u32> {
        Some(self.of[c as usize]).filter(|&k| k != u32::MAX)
    }

    /// The live coarse columns with their live index, ascending.
    fn columns(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        (self.of.iter().enumerate()).filter_map(|(c, &k)| (k != u32::MAX).then_some((c, k)))
    }
}

/// A wide level's weighted rows by component, ascending.
type ByComponent = Vec<(u32, u32)>;

/// A wide level's weighted rows on component `comp`.
fn rows_on(by_comp: &ByComponent, comp: u32) -> impl Iterator<Item = usize> + '_ {
    let lo = by_comp.partition_point(|e| e.0 < comp);
    let hi = by_comp.partition_point(|e| e.0 <= comp);
    by_comp[lo..hi].iter().map(|&(_, i)| i as usize)
}

/// `U = A_r Z` a level at a time, through `A`'s rows split around `e`.
struct Lift<'a, 's> {
    split: &'a SplitDesign<'s>,
    rows: SplitRows<'a, DynamicKept<'a>, TermBlock<'a>>,
    gauges: &'a Gauges<'a>,
    p: usize,
}

impl Lift<'_, '_> {
    /// Level `level`'s segment.
    fn segment(&self, level: usize) -> Range<usize> {
        self.split.incidence.segments().rows(level)
    }

    /// Level `level`'s rows that carry weight.
    fn weighted(&self, level: usize) -> impl Iterator<Item = usize> + '_ {
        self.segment(level).filter(|&i| self.rows.scale(i) > 0.0)
    }

    /// `(A_k Z)_{i,c}` for channel `j` of row `i`'s component.
    fn lifted(&self, i: usize, j: usize) -> f64 {
        self.gauges.lifted(i, j, self.rows.scale(i))
    }

    /// Level `level`'s moments and fit, and each column's energy on it after and before the fit:
    /// `‖U‖²` there past its [`rounding_slack`], else 0, and `‖A_k Z‖²` there. The fit's energies are sums of squared residuals, no
    /// cancellation: measured on the tests' panels, a part `e` absorbs exactly reaches at most
    /// 1.6e-16 of its slack, a live part at least 3.3e13 times it.
    fn fit(&self, level: usize) -> (LevelFit, Vec<(f64, f64)>) {
        let (gauges, p) = (self.gauges, self.p);
        let comps = &gauges.touched()[level];
        let t = comps.len() * p;
        let (mut pre, mut moments) = (vec![0.0; t], vec![0.0; t * p]);
        // A level's rows' moments in order, then `solve`, then `remove` per row: the projection's.
        for i in self.weighted(level) {
            let k = comps.binary_search(&gauges.component(i)).expect("touched");
            for j in 0..p {
                let v = self.lifted(i, j);
                pre[k * p + j] += v * v;
                (self.rows).add_moment(i, v, &mut moments[(k * p + j) * p..][..p]);
            }
        }
        let mut beta = moments.clone();
        (beta.chunks_exact_mut(p)).for_each(|b| self.rows.solve(level, b));
        let blocks = self.component_blocks(level, comps, &beta);
        let rows = self.segment(level).len();
        let energy = (0..t)
            .map(|a| {
                let e = blocks[(a / p) * p * p + (a % p) * (p + 1)];
                let e = if e > rounding_slack(rows, pre[a]) {
                    e
                } else {
                    0.0
                };
                (e, pre[a])
            })
            .collect();
        (LevelFit { moments, beta }, energy)
    }

    /// Each touched component's own `p × p` block of `UᵀU`: its rows' residual Gram plus
    /// `β_κᵀ G_¬κ β_κ` from the level's other rows. `UᵀU = (A_k Z)ᵀ(A_k Z) − sᵀ G_l⁻¹ s` would lose
    /// the digits the fit absorbs, the null modes' among them (block-angular least squares: Golub &
    /// Plemmons 1980).
    fn component_blocks(&self, level: usize, comps: &[u32], beta: &[f64]) -> Vec<f64> {
        let (gauges, p) = (self.gauges, self.p);
        let block = p * p;
        let (mut residual, mut gram) = (
            vec![0.0; comps.len() * block],
            vec![0.0; comps.len() * block],
        );
        let (mut b, mut u) = (vec![0.0; p], vec![0.0; p]);
        for i in self.weighted(level) {
            let k = (comps.binary_search(&gauges.component(i))).expect("touched component");
            self.rows.row(i, |q, a| b[q] = a);
            for (j, v) in u.iter_mut().enumerate() {
                let fit = &beta[(k * p + j) * p..][..p];
                *v = self.rows.remove(i, self.lifted(i, j), fit);
            }
            for (x, y) in (0..p).flat_map(|x| (0..p).map(move |y| (x, y))) {
                residual[k * block + x * p + y] += u[x] * u[y];
                gram[k * block + x * p + y] += b[x] * b[y];
            }
        }
        // `G_¬κ` as prefix plus suffix sums: `G − G_κ` would cancel where `κ` holds the level.
        let mut before = vec![0.0; (comps.len() + 1) * block];
        let mut after = vec![0.0; (comps.len() + 1) * block];
        for k in 0..comps.len() {
            for e in 0..block {
                before[(k + 1) * block + e] = before[k * block + e] + gram[k * block + e];
            }
        }
        for k in (0..comps.len()).rev() {
            for e in 0..block {
                after[k * block + e] = after[(k + 1) * block + e] + gram[k * block + e];
            }
        }
        for k in 0..comps.len() {
            let rest = |q: usize, o: usize| {
                before[k * block + q * p + o] + after[(k + 1) * block + q * p + o]
            };
            for (x, y) in (0..p).flat_map(|x| (0..p).map(move |y| (x, y))) {
                let (bx, by) = (&beta[(k * p + x) * p..][..p], &beta[(k * p + y) * p..][..p]);
                let share: f64 = (0..p)
                    .flat_map(|q| (0..p).map(move |o| (q, o)))
                    .map(|(q, o)| bx[q] * rest(q, o) * by[o])
                    .sum();
                residual[k * block + x * p + y] += share;
            }
        }
        residual
    }

    /// A wide level's own blocks of `(A_k Z)ᵀ(A_k Z)`, unprojected, and its rows by component.
    fn wide_blocks(&self, level: usize, comps: &[u32]) -> (Vec<f64>, ByComponent) {
        let (gauges, p) = (self.gauges, self.p);
        let mut blocks = vec![0.0; comps.len() * p * p];
        let (mut lifted, mut by_comp) = (vec![0.0; p], Vec::new());
        for i in self.weighted(level) {
            let c = gauges.component(i);
            let k = comps.binary_search(&c).expect("touched component");
            by_comp.push((c, i as u32));
            lifted
                .iter_mut()
                .enumerate()
                .for_each(|(j, v)| *v = self.lifted(i, j));
            let block = &mut blocks[k * p * p..][..p * p];
            for (a, &va) in lifted.iter().enumerate() {
                for (b, &vb) in lifted.iter().enumerate() {
                    block[a * p + b] += va * vb;
                }
            }
        }
        by_comp.sort_unstable();
        (blocks, by_comp)
    }

    /// `S₀`'s lower triplets over the live columns, the wide levels' rows `s` bordering it, and
    /// each wide level's rows by component. Each level's own blocks form here, after the decline,
    /// and drop once emitted.
    fn coarse_matrix(
        &self,
        fits: &[LevelFit],
        live: &Live,
    ) -> (Piece, WideRows, Vec<Option<ByComponent>>) {
        let (gauges, p) = (self.gauges, self.p);
        let touched = gauges.touched();
        let blocks: Vec<(Vec<f64>, Option<ByComponent>)> = (0..fits.len())
            .into_par_iter()
            .map(|level| match gauges.is_wide(level) {
                true => {
                    let (blocks, by_comp) = self.wide_blocks(level, &touched[level]);
                    (blocks, Some(by_comp))
                }
                false => (
                    self.component_blocks(level, &touched[level], &fits[level].beta),
                    None,
                ),
            })
            .collect();
        let mut lower = Vec::new();
        let mut wide = WideRows {
            ptr: vec![0],
            cols: Vec::new(),
            vals: Vec::new(),
            gram: Vec::new(),
            inverse: Vec::new(),
            at: Vec::new(),
        };
        let (mut wide_rows, mut g_inv) = (Vec::with_capacity(fits.len()), vec![0.0; p]);
        let levels = fits.iter().zip(touched).zip(blocks);
        for (level, ((fit, comps), (blocks, by_comp))) in levels.enumerate() {
            let t = comps.len() * p;
            let column = |a: usize| live.get(comps[a / p] * p as u32 + (a % p) as u32);
            let entry = |a: usize, b: usize| (a / p) * p * p + (a % p) * p + b % p;
            for a in 0..t {
                let Some(ca) = column(a) else { continue };
                let end = (a / p + 1) * p;
                for b in a..end {
                    if let Some(cb) = column(b) {
                        lower.push((ca, cb, blocks[entry(a, b)]));
                    }
                }
                if by_comp.is_some() {
                    continue;
                }
                let s = &fit.moments[a * p..][..p];
                for b in end..t {
                    if let Some(cb) = column(b) {
                        let beta = &fit.beta[b * p..][..p];
                        let fitted: f64 = s.iter().zip(beta).map(|(s, b)| s * b).sum();
                        lower.push((ca, cb, -fitted));
                    }
                }
            }
            if by_comp.is_some() {
                g_inv.fill(1.0);
                self.rows.solve(level, &mut g_inv);
                for (k, &inverse) in g_inv.iter().enumerate() {
                    let g = gauges.eliminated_blocks[level * p + k];
                    // A column `G_l` zeroes is zero on every row: it borders nothing.
                    if g == 0.0 {
                        continue;
                    }
                    for a in 0..t {
                        if let Some(c) = column(a) {
                            wide.cols.push(c);
                            wide.vals.push(fit.moments[a * p + k]);
                        }
                    }
                    wide.ptr.push(wide.cols.len());
                    wide.gram.push(g);
                    wide.inverse.push(inverse);
                    wide.at.push((level as u32, k as u32));
                }
            }
            wide_rows.push(by_comp);
        }
        (lower, wide, wide_rows)
    }

    /// `SZ₀ = A_kᵀ U` off the `absorbed` unknowns, one live column at a time over the levels
    /// touching its component; a wide level adds only its own component's rows unprojected, the
    /// wide-level correction projecting them. A column's entries sum by unknown as they arrive, in
    /// the order they came, as a dense accumulator would: the scratch holds the unknowns the column
    /// reaches, about 24 B each, and the tasks are fixed, so neither depends on the thread count.
    ///
    /// `SZ` takes no budget of its own, unlike the factor, whose fill the ordering decides: a
    /// column's nonzeros are unknowns its rows reach, so `SZ` holds at most each visited row's kept
    /// slots once per column of the `t` components its level touches (a wide level's rows once per
    /// channel of their own), `p t` times the design's kept nonzeros on those rows. Counted on the
    /// tests' panels and on 3000-firm panels up to 651k rows, the unknowns each live column (and
    /// each row of `F`) reaches came to at most 1.7 a row.
    fn projected_columns(
        &self,
        fits: &[LevelFit],
        wide_rows: &[Option<ByComponent>],
        live: &Live,
        levels: &ComponentLevels,
        absorbed: &Absorbed,
    ) -> Vec<Piece> {
        let (gauges, p) = (self.gauges, self.p);
        let touched = gauges.touched();
        let live_columns: Vec<(usize, u32)> = live.columns().collect();
        let work = |c: usize| -> usize {
            (levels.of(c / p).iter())
                .map(|&l| match &wide_rows[l as usize] {
                    Some(by_comp) => rows_on(by_comp, (c / p) as u32).count(),
                    None => self.segment(l as usize).len(),
                })
                .sum()
        };
        let tasks = cut(live_columns.len(), SZ_TASK, |k| work(live_columns[k].0));
        (tasks.par_iter())
            .map(|task| {
                let (mut out, mut sums) = (Vec::new(), FxHashMap::<u32, f64>::default());
                let mut column = Vec::new();
                for &(c, col) in &live_columns[task.clone()] {
                    let (comp, j) = (c / p, c % p);
                    let mut visit = |i: usize, u: f64| {
                        if u != 0.0 {
                            self.rows.scatter(i, u, |d, v| {
                                if !absorbed.contains(d) {
                                    *sums.entry(d as u32).or_insert(0.0) += v;
                                }
                            });
                        }
                    };
                    for &level in levels.of(comp) {
                        let level = level as usize;
                        if let Some(by_comp) = &wide_rows[level] {
                            rows_on(by_comp, comp as u32).for_each(|i| visit(i, self.lifted(i, j)));
                            continue;
                        }
                        let a = touched[level]
                            .binary_search(&(comp as u32))
                            .expect("touched");
                        let beta = &fits[level].beta[(a * p + j) * p..][..p];
                        for i in self.weighted(level) {
                            let on = gauges.component(i) as usize == comp;
                            let v = if on { self.lifted(i, j) } else { 0.0 };
                            visit(i, self.rows.remove(i, v, beta));
                        }
                    }
                    column.extend(sums.drain().filter(|&(_, v)| v != 0.0));
                    column.sort_unstable_by_key(|e| e.0);
                    out.extend(column.drain(..).map(|(d, v)| (col, d, v)));
                }
                out
            })
            .collect()
    }

    /// `F = A_kᵀ A_e` off the `absorbed` unknowns, one column per wide-level row, summed by unknown
    /// as [`projected_columns`](Self::projected_columns) sums. Like `SZ`, it takes no budget: a
    /// column holds at most the kept slots of its wide level's rows, at most `p` columns a level.
    fn wide_coupling(&self, wide: &WideRows, absorbed: &Absorbed) -> Vec<Piece> {
        (wide.at.par_iter().enumerate())
            .map(|(h, &(level, k))| {
                let mut sums = FxHashMap::<u32, f64>::default();
                for i in self.weighted(level as usize) {
                    let mut a = 0.0;
                    self.rows.row(i, |c, v| {
                        if c == k as usize {
                            a = v;
                        }
                    });
                    self.rows.scatter(i, 1.0, |d, v| {
                        if !absorbed.contains(d) {
                            *sums.entry(d as u32).or_insert(0.0) += v * a;
                        }
                    });
                }
                let mut column: Vec<(u32, f64)> =
                    sums.into_iter().filter(|&(_, v)| v != 0.0).collect();
                column.sort_unstable_by_key(|e| e.0);
                column.into_iter().map(|(d, v)| (h as u32, d, v)).collect()
            })
            .collect()
    }
}

/// `0..n` cut into consecutive ranges whose `size`s sum to at least `min`, the last maybe less.
fn cut(n: usize, min: usize, size: impl Fn(usize) -> usize) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let (mut first, mut total) = (0, 0);
    for k in 0..n {
        total += size(k);
        if total >= min {
            ranges.push(first..k + 1);
            (first, total) = (k + 1, 0);
        }
    }
    if first < n {
        ranges.push(first..n);
    }
    ranges
}
