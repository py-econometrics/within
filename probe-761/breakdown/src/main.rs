//! timings <rows> <columns> <tol> <default|schwarz>: a call's breakdown three ways.
use inflight::{Closed, Control, Listen, Opened, Reports, Timings};
use rand::{rngs::SmallRng, RngExt, SeedableRng};
use std::{collections::BTreeMap, sync::Mutex, time::{Duration, Instant}};
use within::config::{LsmrOptions, PreconditionerConfig};
use within::{Effect, Step};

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

/// Per name, the time during which at least one scope of that name ran.
#[derive(Default)]
struct Busy(Mutex<BTreeMap<&'static str, (usize, Option<Instant>, Duration)>>);
impl Listen<Step> for Busy {
    fn open(&self, s: &Step) -> Opened<'_, Step> {
        let mut m = self.0.lock().unwrap();
        let e = m.entry(s.name()).or_default();
        if e.0 == 0 { e.1 = Some(Instant::now()); }
        e.0 += 1;
        Opened::Same
    }
    fn closed(&self, c: Closed) {
        let mut m = self.0.lock().unwrap();
        let e = m.get_mut(c.name).unwrap();
        e.0 -= 1;
        if e.0 == 0 { e.2 += e.1.take().unwrap().elapsed(); }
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
        let f = if k == 1 {
            let r = within::solve_with(design, ys[0], None, &opts, pre, c).unwrap();
            (r.time_total, r.time_setup, r.time_solve)
        } else {
            let r = within::solve_batch_with(design, &ys, None, &opts, pre, c).unwrap();
            (r.time_total, r.time_setup, r.time_solve.iter().cloned().fold(0., f64::max))
        };
        (t.elapsed().as_secs_f64(), f)
    };
    run(&());
    let (sum, busy, tree) = (Timings::new(), Busy::default(), Tree::default());
    let (wall, (total, setup, solve)) = run(&(&sum, &(&busy, &tree)));
    println!("wall {wall:.4} | fields: total {total:.4} setup {setup:.4} solve(max) {solve:.4}");
    let busy = busy.0.into_inner().unwrap();
    println!("{:<12} {:>8} {:>8}", "name", "summed", "busy");
    for (n, d) in sum.totals() { println!("{n:<12} {:8.4} {:8.4}", d.as_secs_f64(), busy[n].2.as_secs_f64()); }
    let tree = tree.0.into_inner().unwrap();
    println!("{:>8} {:>8} {:>5}  path", "incl", "self", "n");
    for (p, (d, c)) in &tree {
        let kids: Duration = tree.iter().filter(|(q, _)| q.rsplit_once('/').is_some_and(|(up, _)| up == p)).map(|(_, v)| v.0).sum();
        println!("{:8.4} {:8.4} {c:5}  {p}", d.as_secs_f64(), d.as_secs_f64() - kids.as_secs_f64());
    }
}
