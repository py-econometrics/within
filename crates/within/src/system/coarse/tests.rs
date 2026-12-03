//! The coarse matrix's factor, the gluing's components and gauges, and their declines.

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

use super::factor::CoarseFactor;
use super::glue::check_budget;

use super::glue::Gauges;
use super::CoarseDecline;
use crate::design::{Design, Effect};
use crate::system::blocks::{row_dot, DynamicKept, RowScale};
use crate::system::ReducedDesign;

/// A low-mobility panel, rows sorted by worker: `per_firm` stayers per firm with 6–8 rows each,
/// one mover per firm with a long spell there and one row at the next firm (unglued there), and a
/// wide worker with one row at each of `wide` firms; and a closed pair of firms, three workers with
/// six rows at each, a component whose gauges `e` absorbs. The second slope is noise but `exp − 4`
/// on firm 0's rows, so it drops on firm 0.
struct Panel {
    worker: Vec<u32>,
    firm: Vec<u32>,
    year: Vec<u32>,
    experience: Vec<f64>,
    second: Vec<f64>,
    weights: Vec<f64>,
}

fn panel(firms: u32, per_firm: u32, wide: u32, seed: u64) -> Panel {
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
    fn design(&self, slopes: usize, year: bool, weighted: bool) -> ReducedDesign<'_> {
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

/// Each gauge is its anchor channel's caller column on its component's rows, one scale per
/// component: the intercept, the slope, and the second slope through firm 0, where it drops.
#[test]
fn a_gauge_is_its_callers_column_on_its_component() {
    let panel = panel(12, 2, 0, 11);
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
    let decline = |d: &ReducedDesign<'_>| Gauges::glue(d).err();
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

/// Each gauge, lifted, is `A_k`'s product with its dense column of `Z` as `SplitRows::dot`
/// computes it (`row_dot` over every kept term), bit for bit, on its component's rows.
#[test]
fn a_lifted_gauge_rounds_as_the_system_matrix() {
    let panel = panel(12, 2, 0, 13);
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

/// Each budget alone: the levels' blocks (a level touching 2 components at `p = 2` bounds 10
/// values, within 2 per observation from 5 rows) and the factor (3 values).
#[test]
fn declines_past_the_budget() {
    let touched = [vec![0, 1]];
    assert!(check_budget(&touched, 2, 5).is_ok());
    assert_eq!(check_budget(&touched, 2, 4), Err(CoarseDecline::OverBudget));
    let identity = || vec![(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)];
    assert!(CoarseFactor::new(3, identity(), 3).is_ok());
    let decline = CoarseFactor::new(3, identity(), 2).err();
    assert_eq!(decline, Some(CoarseDecline::OverBudget));
}

/// A coarse matrix holding a NaN, as an overflowed energy leaves it, factors to a decline.
#[test]
fn a_non_finite_coarse_matrix_declines() {
    let lower = vec![(0, 0, 1.0), (0, 1, f64::NAN), (1, 1, 1.0)];
    let decline = CoarseFactor::new(2, lower, 100).err();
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
        let factor = CoarseFactor::new(3000, lower.clone(), 30_000).unwrap();
        let error = backward(&lower, &factor, 3000);
        assert!(error <= 1e-13, "{error:e}");
    }

    /// The solve is a reflexive generalized inverse, `X S₀ X = X`.
    /// Measured on the 1500-component ring: 5.0e-9, the ring's conditioning on rounding; null
    /// pivots factored as 1 instead leave 0.52.
    #[test]
    fn a_long_ring_solve_is_a_reflexive_inverse() {
        let lower = ring(1500, 0, 3);
        let factor = CoarseFactor::new(3000, lower.clone(), 30_000).unwrap();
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

/// The wide worker's level touches 6 components, each mover's 2.
#[test]
fn levels_touch_their_components() {
    let panel = panel(12, 2, 6, 7);
    let design = panel.design(1, true, false);
    let gauges = Gauges::glue(&design).unwrap();
    let touched = gauges.touched();
    assert_eq!(touched.iter().map(Vec::len).max(), Some(6));
    assert_eq!(touched.iter().filter(|comps| comps.len() == 2).count(), 12);
    assert_eq!(gauges.width(), 2);
}
