//! timings <rows> <columns> <tol> <default|schwarz>: a call's breakdown three ways.
use inflight::{Closed, Control, Listen, Opened, Reports, Timings as Summed};
use rand::{rngs::SmallRng, RngExt, SeedableRng};
use std::{collections::BTreeMap, sync::Mutex, time::{Duration, Instant}};
use within::config::{LsmrOptions, PreconditionerConfig};
use within::{Effect, Step, Timer};

/// Per path, inclusive time, summed; `self` is a path's time less its children's.
#[derive(Default)]
struct Tree(Mutex<BTreeMap<String, (Duration, usize)>>);
struct At<'t> { tree: &'t Tree, path: String }
impl Listen<Step> for Tree {
    fn open(&self, s: &Step) -> Opened<'_, Step> { Opened::With(Box::new(At { tree: self, path: s.name().into() })) }
}
impl Listen<Step> for At<'_> {
    fn open(&self, s: &Step) -> Opened<'_, Step> {
        Opened::With(Box::new(At { tree: self.tree, path: format!("{}/{}", self.path, s.name()) }))
    }
    fn closed(&self, c: Closed) {
        let mut m = self.tree.0.lock().unwrap();
        let e = m.entry(self.path.clone()).or_default();
        e.0 += c.elapsed; e.1 += 1;
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (n, k, tol): (usize, usize, f64) = (a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap());
    let mut rng = SmallRng::seed_from_u64(42);
    let firms = (n / 230).max(1);
    let l: Vec<Vec<u32>> = vec![(0..n).map(|i| (i / 10) as u32).collect(), (0..n).map(|i| (i % firms) as u32).collect(), (0..n).map(|i| (i % 10) as u32).collect()];
    let ys: Vec<Vec<f64>> = (0..k).map(|_| (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()).collect();
    let ys: Vec<&[f64]> = ys.iter().map(|y| &y[..]).collect();
    let none: [&[f64]; 0] = [];
    let opts = LsmrOptions { tol, maxiter: 20_000, ..Default::default() };
    let run = |listen: &dyn Listen<Step>| {
        let design: Vec<Effect> = l.iter().map(|l| Effect::new(&l[..], true, none).unwrap()).collect();
        let pre = if a[4] == "schwarz" { PreconditionerConfig::Schwarz(within::Schwarz::default()) } else { PreconditionerConfig::default() };
        let c = Control::listening(listen);
        let t = Instant::now();
        if k == 1 {
            let _ = within::solve_with(design, ys[0], None, &opts, pre, c).unwrap();
        } else {
            let _ = within::solve_batch_with(design, &ys, None, &opts, pre, c).unwrap();
        }
        t.elapsed().as_secs_f64()
    };
    run(&());
    let (sum, busy, tree) = (Summed::new(), Timer::default(), Tree::default());
    let wall = run(&(&sum, &(&busy, &tree)));
    println!("wall {wall:.4}\n{:<12} {:>8} {:>8}", "name", "summed", "busy");
    let summed = sum.totals();
    let t = busy.timings();
    let parts = [("within", t.total), ("setup", t.setup), ("design", t.design), ("diagonal", t.diagonal), ("schwarz", t.schwarz),
        ("solve", t.solve), ("rhs", t.rhs), ("lsmr", t.lsmr), ("fit", t.fit), ("escalation", t.escalation)];
    for (n, d) in parts.into_iter().filter(|(_, d)| !d.is_zero()) {
        println!("{n:<12} {:8.4} {:8.4}", summed[n].as_secs_f64(), d.as_secs_f64());
    }
    let tree = tree.0.into_inner().unwrap();
    println!("{:>8} {:>8} {:>5}  path", "incl", "self", "n");
    for (p, (d, c)) in &tree {
        let kids: Duration = tree.iter().filter(|(q, _)| q.rsplit_once('/').is_some_and(|(up, _)| up == p)).map(|(_, v)| v.0).sum();
        println!("{:8.4} {:8.4} {c:5}  {p}", d.as_secs_f64(), d.as_secs_f64() - kids.as_secs_f64());
    }
}
