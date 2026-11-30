//! The rigid coarse space against the `S` LSMR applies, its gauges, its declines and its thread
//! invariance; its factor on matrices with null modes.

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rstest::rstest;
use schwarz_precond::{MemBuffer, MemStack, Operator};

use super::factor::CoarseFactor;
use super::glue::check_budget;

use super::glue::Gauges;
use super::{CoarseDecline, CoarseSpace};
use crate::design::{Design, Effect};
use crate::system::blocks::{row_dot, DynamicKept, RowScale};
use crate::system::{ReducedDesign, SystemMatrix};

/// A low-mobility panel, rows sorted by worker: `per_firm` stayers per firm with 6–8 rows each,
/// one mover per firm with a long spell there and one row at the next firm (unglued there), and a
/// wide worker with one row at each of `wide` firms; and a closed pair of firms, three workers with
/// six rows at each, a component whose gauges `e` absorbs. The second slope is noise but `exp − 4`
/// on firm 0's rows, so it drops on firm 0.
pub(crate) struct Panel {
    worker: Vec<u32>,
    firm: Vec<u32>,
    year: Vec<u32>,
    experience: Vec<f64>,
    second: Vec<f64>,
    weights: Vec<f64>,
}

pub(crate) fn panel(firms: u32, per_firm: u32, wide: u32, seed: u64) -> Panel {
    panel_with(firms, per_firm, wide, 6, seed)
}

/// [`panel`] with each mover's spell at its own firm `spell` rows long.
fn panel_with(firms: u32, per_firm: u32, wide: u32, spell: u32, seed: u64) -> Panel {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut p = Panel {
        worker: vec![],
        firm: vec![],
        year: vec![],
        experience: vec![],
        second: vec![],
        weights: vec![],
    };
    let push = |p: &mut Panel, rng: &mut SmallRng, worker, firm: u32, t: u32, x0: f64| {
        p.worker.push(worker);
        p.firm.push(firm);
        p.year.push(t % 7);
        p.experience.push(x0 + f64::from(t));
        p.second.push(if firm == 0 {
            x0 + f64::from(t) - 4.0
        } else {
            rng.random::<f64>() * 9.0
        });
        p.weights.push(0.5 + rng.random::<f64>() * 1.5);
    };
    let mut worker = 0;
    for f in 0..firms {
        for s in 0..per_firm {
            let x0 = f64::from(rng.random_range(0..3u32));
            for t in 0..6 + (s % 3) {
                push(&mut p, &mut rng, worker, f, t, x0);
            }
            worker += 1;
        }
        for t in 0..spell + 1 {
            let at = if t < spell { f } else { (f + 1) % firms };
            push(&mut p, &mut rng, worker, at, t, 1.0 + f64::from(f % 5));
        }
        worker += 1;
    }
    for (t, f) in (0..firms)
        .step_by((firms / wide.max(1)) as usize)
        .take(wide as usize)
        .enumerate()
    {
        push(&mut p, &mut rng, worker, f, t as u32, 3.0);
    }
    for _ in 0..3 {
        worker += 1;
        let x0 = f64::from(rng.random_range(0..3u32));
        for t in 0..12 {
            push(&mut p, &mut rng, worker, firms + t / 6, t, x0);
        }
    }
    p
}

impl Panel {
    pub(crate) fn design(&self, slopes: usize, year: bool, weighted: bool) -> ReducedDesign<'_> {
        let z = [&self.experience[..], &self.second[..]];
        let mut effects = vec![
            Effect::new(&self.worker, true, z[..slopes].iter().copied()).unwrap(),
            Effect::new(&self.firm, true, z[..slopes].iter().copied()).unwrap(),
        ];
        if year {
            effects.push(Effect::new(&self.year, true, []).unwrap());
        }
        let weights = weighted.then_some(&self.weights[..]);
        Design::new(effects).unwrap().reduce(weights).unwrap()
    }
}

fn solve(space: &CoarseSpace, v: &mut [f64]) {
    let mut buffer = MemBuffer::new(space.scratch());
    space.solve(v, MemStack::new(&mut buffer));
}

fn sub_sz(space: &CoarseSpace, c: &[f64], out: &mut [f64]) {
    let mut buffer = MemBuffer::new(space.scratch());
    space.sub_sz(c, out, MemStack::new(&mut buffer));
}

fn sz_t_mul(space: &CoarseSpace, y: &[f64], out: &mut [f64]) {
    let mut buffer = MemBuffer::new(space.scratch());
    space.sz_t_mul(y, out, MemStack::new(&mut buffer));
}

/// `S x` as LSMR applies it: `A_rᵀ (A_r x)`.
fn s_apply(design: &ReducedDesign<'_>, x: &[f64]) -> Vec<f64> {
    let a = SystemMatrix::new(design);
    let mut buffer = MemBuffer::new(a.scratch());
    let (mut y, mut out) = (vec![0.0; a.nrows()], vec![0.0; a.ncols()]);
    a.apply_with(x, &mut y, MemStack::new(&mut buffer)).unwrap();
    (a.apply_adjoint_with(&y, &mut out, MemStack::new(&mut buffer))).unwrap();
    out
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// `SZ`, `SZᵀ` and `S₀⁻¹` agree with the `S` LSMR applies, through wide and block levels, a third
/// kept term, weighted or not: each column of `SZ` is `S Z e_c`, and `S Z S₀⁻¹ Zᵀ S Z c = S Z c`.
#[rstest]
fn the_space_is_exact_against_the_lsmr_applies(#[values(false, true)] weighted: bool) {
    let panel = panel(12, 2, 6, 7);
    let design = panel.design(1, true, weighted);
    let space = CoarseSpace::rigid(&design).unwrap();
    assert!(space.wide.is_some(), "the wide worker borders S₀");
    // The ring's 12 components live, the closed pair's 2 columns within rounding.
    assert_eq!(space.n_columns(), 2 * 12);
    let (n, m) = (design.unknowns().len(), space.n_columns());
    let mut rng = SmallRng::seed_from_u64(1);
    let y: Vec<f64> = (0..n).map(|_| rng.random::<f64>() - 0.5).collect();
    let mut sz_t_y = vec![0.0; m];
    sz_t_mul(&space, &y, &mut sz_t_y);
    // Measured: columns 4e-16, the transpose 2e-16, the solve 1e-14 (one null pivot).
    for c in 0..m {
        let mut e_c = vec![0.0; m];
        e_c[c] = 1.0;
        let (mut z, mut built) = (vec![0.0; n], vec![0.0; n]);
        space.add_z(&e_c, &mut z);
        sub_sz(&space, &e_c, &mut built);
        built.iter_mut().for_each(|v| *v = -*v);
        let reference = s_apply(&design, &z);
        let scale = norm(&reference);
        assert!(distance(&built, &reference) <= 1e-13 * scale, "column {c}");
        let dot: f64 = reference.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!(
            (sz_t_y[c] - dot).abs() <= 1e-13 * scale * norm(&y),
            "row {c}"
        );
    }
    let c: Vec<f64> = (0..m).map(|_| rng.random::<f64>() - 0.5).collect();
    let mut z = vec![0.0; n];
    space.add_z(&c, &mut z);
    let szc = s_apply(&design, &z);
    let mut d = vec![0.0; m];
    space.z_t_mul(&szc, &mut d);
    solve(&space, &mut d);
    let mut zd = vec![0.0; n];
    space.add_z(&d, &mut zd);
    let szd = s_apply(&design, &zd);
    assert!(distance(&szd, &szc) <= 1e-12 * norm(&szc));
}

/// Each gauge is its anchor channel's caller column on its component's rows, one scale per
/// component: the intercept, the slope, and the second slope through firm 0, where it drops.
#[test]
fn a_gauge_is_its_callers_column_on_its_component() {
    let panel = panel(12, 2, 6, 11);
    let design = panel.design(2, false, true);
    let firm = &design.split.slopes[1];
    assert!(
        (0..12).any(|l| firm.dropped(l).next().is_some()),
        "firm 0 drops a slope"
    );
    let gauges = Gauges::glue(&design).unwrap();
    let order = design.incidence().order();
    let columns = [
        vec![1.0; panel.worker.len()],
        order.permute_in(&panel.experience[..]).into_owned(),
        order.permute_in(&panel.second[..]).into_owned(),
    ];
    // Per component and channel, the ratio on its row of largest caller value.
    let mut scale = vec![(0.0f64, 0.0f64); gauges.n_components() * 3];
    let pairs = || (0..design.n_obs()).flat_map(|i| (0..3).map(move |j| (i, j)));
    let sqrt = design.split.weights.sqrt();
    let at = |i: usize, j: usize| (gauges.lifted(i, j, sqrt.at(i)), sqrt.at(i) * columns[j][i]);
    for (i, j) in pairs() {
        let ((lifted, expected), k) = (at(i, j), gauges.component(i) as usize * 3 + j);
        if expected.abs() > scale[k].1.abs() {
            scale[k] = (lifted / expected, expected);
        }
    }
    // Measured: 3e-15 of the largest lifted value.
    for (i, j) in pairs() {
        let ((lifted, expected), k) = (at(i, j), gauges.component(i) as usize * 3 + j);
        let (ratio, largest) = scale[k];
        let error = (lifted - ratio * expected).abs();
        assert!(
            error <= 1e-13 * (ratio * largest).abs(),
            "row {i}, channel {j}"
        );
    }
}

/// Declines: no kept term with `e`'s columns; intercepts only, where every spell glues into one
/// component and no level touches two; and spells of one row, which glue nothing.
#[test]
fn declines_without_an_anchor_a_live_column_or_a_rigid_component() {
    let panel = panel(12, 2, 6, 3);
    let effects = vec![
        Effect::new(&panel.worker, true, [&panel.experience[..]]).unwrap(),
        Effect::new(&panel.firm, true, []).unwrap(),
    ];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    let decline = |d: &ReducedDesign<'_>| CoarseSpace::rigid(d).err();
    assert_eq!(decline(&design), Some(CoarseDecline::NoAnchorTerm));
    assert_eq!(
        decline(&panel.design(0, false, false)),
        Some(CoarseDecline::NoLiveColumn)
    );
    let worker: Vec<u32> = (0..60).map(|i| i / 3).collect();
    let firm: Vec<u32> = (0..60).map(|i| i % 3 + 3 * (i / 18)).collect();
    let z: Vec<f64> = (0..60).map(|i| f64::from(i * 7 % 11)).collect();
    let effects = vec![
        Effect::new(&worker, true, [&z[..]]).unwrap(),
        Effect::new(&firm, true, [&z[..]]).unwrap(),
    ];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    assert_eq!(decline(&design), Some(CoarseDecline::NoRigidComponent));
}

/// Every piece the build splits over levels, wide-level rows and `SZ` tasks gives the same bits at every
/// pool size.
#[test]
fn the_space_is_bitwise_identical_across_thread_counts() {
    let panel = panel(1000, 3, 46, 5);
    let design = panel.design(1, true, true);
    let bits = || {
        let space = CoarseSpace::rigid(&design).unwrap();
        let mut v: Vec<f64> = (0..space.n_columns()).map(|i| (i as f64).sin()).collect();
        solve(&space, &mut v);
        let wide = space.wide.as_ref().expect("the wide worker borders S₀");
        let (mut zt, mut z) = (
            vec![0.0; space.n_columns()],
            vec![0.0; design.unknowns().len()],
        );
        let x: Vec<f64> = (0..z.len()).map(|i| (i as f64).cos()).collect();
        space.z_t_mul(&x, &mut zt);
        space.add_z(&v, &mut z);
        [
            &zt,
            &z,
            &space.sz.col_val,
            &space.sz.row_val,
            &wide.f.col_val,
            &wide.rows.vals,
            space.factor.values(),
            &v,
        ]
        .map(|x| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
    };
    inflight::parallel::testing::assert_pool_independent(bits);
}

/// `‖S₀ y − x‖ / (‖S₀‖ ‖y‖)` for `x = S₀ z`, `y = S₀⁺ x`, with `S₀ = Zᵀ SZ` from the space's own
/// products and `‖S₀‖` by power iteration; and `SZ`'s adjoint mismatch against `SZᵀ`.
fn backward(space: &CoarseSpace, n: usize) -> (f64, f64) {
    let m = space.n_columns();
    let s0 = |v: &[f64]| {
        let mut sz = vec![0.0; n];
        sub_sz(space, v, &mut sz);
        let mut out = vec![0.0; m];
        space.z_t_mul(&sz, &mut out);
        out.iter().map(|x| -x).collect::<Vec<f64>>()
    };
    let z: Vec<f64> = (0..m).map(|i| (i as f64 * 0.7).sin()).collect();
    let x = s0(&z);
    let mut y = x.clone();
    solve(space, &mut y);
    let r: Vec<f64> = s0(&y).iter().zip(&x).map(|(a, b)| a - b).collect();
    let (mut v, mut s0_norm) = (z.clone(), 0.0);
    for _ in 0..30 {
        let sv = s0(&v);
        s0_norm = norm(&sv) / norm(&v);
        v = sv;
    }
    let w: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).cos()).collect();
    let (mut sz, mut szt) = (vec![0.0; n], vec![0.0; m]);
    sub_sz(space, &z, &mut sz);
    sz_t_mul(space, &w, &mut szt);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let adjoint = (dot(&sz, &w) + dot(&z, &szt)).abs() / dot(&sz, &w).abs();
    (norm(&r) / (s0_norm * norm(&y)), adjoint)
}

/// #607's hub battle (`proto/reduced-complement` 495d76e1): `clusters` blocks of 4 firms × 20
/// workers glue internally; each of `wide` workers spreads `rows` over `reach` clusters with
/// slopes `1e-4` apart per spell, full rank but too ill-conditioned to glue. `flat` drops that
/// spread (singular per component); `shared` gives the firms the workers' slopes.
#[derive(Clone, Copy, Debug)]
struct WidePanel {
    clusters: usize,
    rows: usize,
    wide: usize,
    reach: usize,
    slopes: usize,
    weighted: bool,
    flat: bool,
    shared: bool,
}

/// The battle's rows: worker, firm, the workers' slopes `x`, the firms' `z`, weights.
type WideData = (Vec<u32>, Vec<u32>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>);

impl WidePanel {
    const BASE: Self = Self {
        clusters: 60,
        rows: 3_000,
        wide: 1,
        reach: 60,
        slopes: 1,
        weighted: false,
        flat: false,
        shared: false,
    };

    fn data(&self) -> WideData {
        let s = self.slopes;
        let (mut worker, mut firm, mut w) = (vec![], vec![], vec![]);
        let (mut x, mut z) = (vec![vec![]; s], vec![vec![]; s]);
        for k in 0..self.clusters {
            for v in 0..20 {
                for i in 0..2 * (s + 1) {
                    worker.push((20 * k + v) as u32);
                    firm.push((4 * k + (v + i % 2) % 4) as u32);
                    for q in 0..s {
                        x[q].push((i as f64).powi(q as i32 + 1) / (q as f64 + 1.0));
                        z[q].push(((k * 131 + v * 17 + i * 7 + q * 5) % 23) as f64);
                    }
                    w.push(1.0 + (i % 3) as f64 * 0.5);
                }
            }
        }
        let stride = (self.clusters / self.wide).max(1);
        for h in 0..self.wide {
            for j in 0..self.rows {
                let cluster = (h * stride + j % self.reach) % self.clusters;
                worker.push((20 * self.clusters + h) as u32);
                firm.push((4 * cluster) as u32);
                let alt = (j / self.reach) % (s + 1);
                for q in 0..s {
                    let spread = f64::from(u8::from(!self.flat && alt == q + 1)) * 1e-4;
                    x[q].push(2.0 + q as f64 + cluster as f64 * 1e-3 + spread);
                    z[q].push(((j * 13 + q * 3) % 29) as f64);
                }
                w.push(if j % 7 == 0 {
                    0.0
                } else {
                    0.5 + (j % 3) as f64
                });
            }
        }
        if self.shared {
            z = x.clone();
        }
        (worker, firm, x, z, w)
    }
}

/// A ring of 1500 components with a worker wide over 60. In AMD's order for its firms as numbered,
/// the ring is one elimination path that grows its null pivots' rounding: bordered, the coarse
/// solve keeps a backward error of 2.9e-10 (measured), ample for a preconditioner's correction.
/// Numbered backwards, it solves at rounding (measured 5.5e-16).
#[test]
fn a_long_ring_factors_bordered() {
    let mut panel = panel(1500, 2, 60, 5);
    for (bound, mirrored) in [(1e-8, false), (1e-13, true)] {
        if mirrored {
            panel.firm.iter_mut().for_each(|f| *f = 1501 - *f);
        }
        let design = panel.design(1, true, true);
        let space = CoarseSpace::rigid(&design).unwrap();
        let (error, adjoint) = backward(&space, design.unknowns().len());
        assert!(error <= bound && adjoint <= 1e-13, "{error:e}, {adjoint:e}");
    }
}

/// A worker just short of wide enters `S₀` as a clique of 40 columns over a 200-component ring: in
/// AMD's order the factor stays within its budget and solves stably.
#[test]
fn a_clique_on_a_ring_keeps_the_factor_in_budget() {
    let panel = panel(200, 2, 20, 5);
    let design = panel.design(1, true, true);
    let space = CoarseSpace::rigid(&design).unwrap();
    assert!(space.wide.is_none(), "the worker is not wide");
    let (error, _) = backward(&space, design.unknowns().len());
    assert!(error <= 1e-13, "{error:e}");
}

/// #607's hub battle bordered: one wide worker over every cluster, four disjoint or overlapping,
/// zero weights, a flat wide worker (`S₀` singular per component), shared slopes and two slopes.
/// Measured backward errors ≤ 2.9e-15, adjoint mismatches ≤ 7.6e-15.
#[rstest]
fn the_wide_level_battle_solves_bordered() {
    let base = WidePanel::BASE;
    let variants = [
        (
            4,
            WidePanel {
                wide: 4,
                reach: 15,
                rows: 750,
                ..base
            },
        ),
        (
            7,
            WidePanel {
                wide: 4,
                rows: 750,
                ..base
            },
        ),
        (
            1,
            WidePanel {
                weighted: true,
                ..base
            },
        ),
        (0, WidePanel { flat: true, ..base }),
        (
            0,
            WidePanel {
                shared: true,
                ..base
            },
        ),
        (
            2,
            WidePanel {
                slopes: 2,
                rows: 4_500,
                ..base
            },
        ),
    ];
    for (_, panel) in variants {
        let (worker, firm, x, z, w) = panel.data();
        let effects = vec![
            Effect::new(&worker, true, x.iter().map(|v| &v[..])).unwrap(),
            Effect::new(&firm, true, z.iter().map(|v| &v[..])).unwrap(),
        ];
        let weights = panel.weighted.then_some(&w[..]);
        let design = Design::new(effects).unwrap().reduce(weights).unwrap();
        let space = CoarseSpace::rigid(&design).unwrap();
        assert!(space.wide.is_some(), "{panel:?}: the workers are wide");
        let (error, adjoint) = backward(&space, design.unknowns().len());
        assert!(
            error <= 1e-13 && adjoint <= 1e-13,
            "{panel:?}: {error:e}, {adjoint:e}"
        );
    }
}

/// Each gauge, lifted, is `A_k`'s product with its dense column of `Z` as `SplitRows::dot`
/// computes it (`row_dot` over every kept term), bit for bit, on its component's rows.
#[test]
fn a_lifted_gauge_rounds_as_the_system_matrix() {
    let panel = panel(12, 2, 6, 13);
    let design = panel.design(2, true, true);
    let (gauges, rows) = (Gauges::glue(&design).unwrap(), design.split.dynamic());
    let (n, kept) = (design.unknowns().len(), DynamicKept::new(&design.split));
    for comp in 0..gauges.n_components() as u32 {
        for j in 0..3 {
            let z = gauges.column(comp, j, n);
            for i in (0..design.n_obs()).filter(|&i| gauges.component(i) == comp) {
                let lifted = gauges.lifted(i, j, rows.scale(i));
                let dot = row_dot(&kept, i, rows.scale(i), |u| z[u]);
                assert_eq!(lifted.to_bits(), dot.to_bits(), "row {i}");
            }
        }
    }
}

/// Every level touching two components holds just two rows, one on each, so `e` absorbs every
/// gauge there: the decline comes from the columns' energies, not from the components alone.
#[test]
fn declines_when_every_column_is_absorbed() {
    let panel = panel_with(12, 2, 0, 1, 5);
    let design = panel.design(1, true, true);
    let gauges = Gauges::glue(&design).expect("levels touch two components");
    assert!(gauges.touched().iter().any(|comps| comps.len() == 2));
    let decline = CoarseSpace::rigid(&design).err();
    assert_eq!(decline, Some(CoarseDecline::NoLiveColumn));
}

/// One stayer per firm and three channels: `S₀` outgrows the observations. Each budget alone: the
/// levels' blocks (a level touching 2 of 4 components at `p = 2` bounds 10 values, within 2 per
/// observation from 5 rows) and the factor (3 values).
#[test]
fn declines_past_the_budget() {
    let panel = panel(12, 1, 6, 5);
    let decline = CoarseSpace::rigid(&panel.design(2, true, true)).err();
    assert_eq!(decline, Some(CoarseDecline::OverBudget));
    let touched = [vec![0, 1]];
    assert!(check_budget(&touched, 2, 4, 5).is_ok());
    assert_eq!(
        check_budget(&touched, 2, 4, 4),
        Err(CoarseDecline::OverBudget)
    );
    let identity = || vec![(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)];
    assert!(CoarseFactor::new(3, identity(), None, 3).is_ok());
    let decline = CoarseFactor::new(3, identity(), None, 2).err();
    assert_eq!(decline, Some(CoarseDecline::OverBudget));
}

/// A coarse matrix holding a NaN, as an overflowed energy leaves it, factors to a decline.
#[test]
fn a_non_finite_coarse_matrix_declines() {
    let lower = vec![(0, 0, 1.0), (0, 1, f64::NAN), (1, 1, 1.0)];
    let decline = CoarseFactor::new(2, lower, None, 100).err();
    assert_eq!(decline, Some(CoarseDecline::NotFinite));
}

/// The factor alone, on matrices built to its shape.
mod matrix {
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};
    use schwarz_precond::{MemBuffer, MemStack};

    use super::super::factor::CoarseFactor;

    /// A ring of `n` components with an intercept and a slope each, joined at one point `x_k` per
    /// link: `Σ_k w_k d_k d_kᵀ` with `d_k = (1, x_k)` on component `k` less the same on `k + 1`.
    /// Each component's rotation that is continuous at its links is null: `n` null modes. `clique`
    /// adds a dense block over the first `clique` components' columns, as a level touching them
    /// would.
    fn ring(n: usize, clique: usize, seed: u64) -> Vec<(u32, u32, f64)> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut dense = vec![0.0; 4 * n * n];
        let add = |a: usize, b: usize, v: f64, dense: &mut Vec<f64>| {
            dense[a.max(b) * 2 * n + a.min(b)] += v;
        };
        for k in 0..n {
            let (x, w) = (rng.random::<f64>() * 9.0, 0.5 + rng.random::<f64>());
            let next = (k + 1) % n;
            let d = [
                (2 * k, 1.0),
                (2 * k + 1, x),
                (2 * next, -1.0),
                (2 * next + 1, -x),
            ];
            for &(a, da) in &d {
                for &(b, db) in &d {
                    if a >= b {
                        add(a, b, w * da * db, &mut dense);
                    }
                }
            }
        }
        let v: Vec<f64> = (0..2 * clique).map(|_| rng.random::<f64>() - 0.5).collect();
        for a in 0..2 * clique {
            for b in 0..=a {
                add(a, b, v[a] * v[b], &mut dense);
            }
        }
        let mut lower = Vec::new();
        for c in 0..2 * n {
            for r in c..2 * n {
                if dense[r * 2 * n + c] != 0.0 {
                    lower.push((c as u32, r as u32, dense[r * 2 * n + c]));
                }
            }
        }
        lower
    }

    /// `S y` over lower triplets.
    fn mul(lower: &[(u32, u32, f64)], y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; y.len()];
        for &(c, r, v) in lower {
            out[r as usize] += v * y[c as usize];
            if r != c {
                out[c as usize] += v * y[r as usize];
            }
        }
        out
    }

    fn norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// `‖S y − x‖ / (‖S‖_F ‖y‖)` for `x = S z`, `y = S⁺x` by the factor.
    fn backward(lower: &[(u32, u32, f64)], factor: &CoarseFactor, dim: usize) -> f64 {
        let z: Vec<f64> = (0..dim).map(|i| (i as f64 * 0.7).sin()).collect();
        let x = mul(lower, &z);
        let mut y = x.clone();
        let mut buffer = MemBuffer::new(factor.scratch());
        factor.solve(&mut y, MemStack::new(&mut buffer));
        let r: Vec<f64> = mul(lower, &y).iter().zip(&x).map(|(a, b)| a - b).collect();
        let frobenius = lower.iter().map(|e| e.2 * e.2).sum::<f64>().sqrt();
        norm(&r) / (frobenius * norm(&y))
    }

    /// A long ring's null modes drop, and the factor solves `S₀` on its range: measured backward
    /// error 1.1e-16 at 1500 components.
    #[test]
    fn a_long_ring_with_null_modes_solves_on_its_range() {
        let lower = ring(1500, 0, 3);
        let factor = CoarseFactor::new(3000, lower.clone(), None, 30_000).unwrap();
        let error = backward(&lower, &factor, 3000);
        assert!(error <= 1e-13, "{error:e}");
    }

    /// The solve is a reflexive generalized inverse, `X S₀ X = X`.
    /// Measured on the 1500-component ring: 5.0e-9, the ring's conditioning on rounding; null
    /// pivots factored as 1 instead leave 0.52.
    #[test]
    fn a_long_ring_solve_is_a_reflexive_inverse() {
        let lower = ring(1500, 0, 3);
        let factor = CoarseFactor::new(3000, lower.clone(), None, 30_000).unwrap();
        let mut buffer = MemBuffer::new(factor.scratch());
        let mut y: Vec<f64> = (0..3000).map(|i| (i as f64 * 1.3).cos()).collect();
        factor.solve(&mut y, MemStack::new(&mut buffer));
        let mut w = mul(&lower, &y);
        factor.solve(&mut w, MemStack::new(&mut buffer));
        let gap: Vec<f64> = w.iter().zip(&y).map(|(a, b)| a - b).collect();
        let error = norm(&gap) / norm(&y);
        assert!(error <= 1e-7, "{error:e}");
    }
}

/// The wide worker's level touches 6 components and is wide, each mover's 2; `e`'s diagonal blocks
/// hold each level's row count (unweighted) and 1 on its slope.
#[test]
fn levels_touch_their_components() {
    let panel = panel(12, 2, 6, 7);
    let design = panel.design(1, true, false);
    let gauges = Gauges::glue(&design).unwrap();
    let touched = gauges.touched();
    let wide: Vec<usize> = (0..touched.len()).filter(|&l| gauges.is_wide(l)).collect();
    assert_eq!(wide.len(), 1);
    assert_eq!(touched[wide[0]].len(), 6);
    assert_eq!(touched.iter().filter(|comps| comps.len() == 2).count(), 12);
    assert_eq!(gauges.width(), 2);
    let segments = design.split.incidence.segments();
    for (l, block) in gauges.eliminated_blocks.chunks_exact(2).enumerate() {
        assert_eq!(block, [segments.rows(l).len() as f64, 1.0], "level {l}");
    }
}

/// The worker's slope is experience and the firm's a second covariate, as on #607's experience +
/// tenure cells; on the closed pair that covariate is `experience − 4` up to `1e-5`, so the
/// workers' fits absorb its gauge but for about `1e-12` of its energy, past the rounding slack.
/// Kept live, such a column's `S₀` diagonal is a rounded remnant the unit-diagonal factor inverts:
/// on #607's mobility 0.001 experience + tenure panel at 100k rows, 5 of them put the two-level
/// map's entries at 1e29 and its exactness on the coarse columns at 0.37, and PCG on the normal
/// equations ran 3000 iterations unconverged (237 under Schwarz alone, 15 without them).
#[test]
fn a_nearly_absorbed_column_is_not_live() {
    let mut panel = panel(12, 2, 0, 7);
    let mut rng = SmallRng::seed_from_u64(5);
    for i in 0..panel.firm.len() {
        if panel.firm[i] >= 12 {
            panel.second[i] = panel.experience[i] - 4.0 + 1e-5 * rng.random::<f64>();
        }
    }
    let effects = vec![
        Effect::new(&panel.worker, true, [&panel.experience[..]]).unwrap(),
        Effect::new(&panel.firm, true, [&panel.second[..]]).unwrap(),
        Effect::new(&panel.year, true, []).unwrap(),
    ];
    let design = Design::new(effects).unwrap().reduce(None).unwrap();
    let space = CoarseSpace::rigid(&design).unwrap();
    // The ring's 12 components, both channels; neither of the closed pair's.
    assert_eq!(space.n_columns(), 2 * 12);
}
