use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use rstest::rstest;
use schwarz_precond::Operator;

use super::blocks::{extend, Turn};
use super::links::CELLS;
use super::*;
use crate::config::DEFAULT_MAX_LINKED;
use crate::design::Design;
use crate::linalg::dot;
use crate::system::SystemMatrix;
use crate::Effect;

/// Four `worker`s per `firm` of a chain, each on its firm and the next, every term with an intercept
/// and `slopes` slopes that hardly differ from it on one worker. Firm 1 has the rows of firm 0 too, which has
/// none.
fn chained(n_firms: u32, slopes: usize) -> ReducedDesign<'static> {
    chained_over(n_firms, slopes, 0, |_| 1.0)
}

/// The same with a row per worker and year, and an intercept per year, if there are any `years`, and
/// with a `weight` per row.
fn chained_over(
    n_firms: u32,
    slopes: usize,
    years: u32,
    weight: impl Fn(u32) -> f64,
) -> ReducedDesign<'static> {
    // More rows than the worker has channels, else it fits them all.
    let per_worker = years.max(5).max(slopes as u32 + 3);
    let rows = (0..4 * n_firms).flat_map(|w| (0..per_worker).map(move |k| (w, k)));
    let on = rows.map(|(w, k)| (w, ((w / 4 + k / 4) % n_firms).max(1)));
    let (workers, firms): (Vec<u32>, Vec<u32>) = on.unzip();
    let mut state = 7u64;
    let mut slope = |_| -> Vec<f64> {
        let noise = |&w: &u32| {
            state = (state.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1);
            f64::from(w % 7) + (state >> 40) as f64 / (1u64 << 24) as f64
        };
        workers.iter().map(noise).collect()
    };
    let z: Vec<Vec<f64>> = (0..2 * slopes).map(&mut slope).collect();
    let (first, second) = z.split_at(slopes);
    let year: Vec<u32> = (0..workers.len() as u32).map(|i| i % per_worker).collect();
    let terms = [(&workers, first), (&firms, second), (&year, &[])];
    let terms = terms.into_iter().take(if years > 0 { 3 } else { 2 });
    let effects = terms
        .map(|(levels, z)| Effect::new(levels, true, z.iter().map(|z| &z[..])).expect("effect"));
    let design = Design::new(effects).expect("design").into_owned();
    let weights: Vec<f64> = (0..workers.len() as u32).map(weight).collect();
    design.reduce(Some(&weights)).expect("reduced")
}

/// `f` on each level alone, of terms of an intercept and a slope at most, and on `A`'s rows.
fn on_levels<T>(design: &ReducedDesign<'_>, f: impl FnOnce(Blocks<[f64; 2]>, &Rows<'_>) -> T) -> T {
    let levels = Levels::new(design);
    let blocks = Blocks::alone(&levels, &()).expect("nothing stops it");
    f(blocks, &Rows::new(&levels, &()).expect("nothing stops it"))
}

/// `S` on the linked coordinates of each of `set`.
fn gram(blocks: &Blocks<[f64; 2]>, rows: &Rows<'_>, set: &[usize]) -> Vec<f64> {
    blocks.gram(rows, set, &()).expect("nothing stops it").0
}

fn linked(design: &ReducedDesign<'_>, most: usize) -> LinkedLevels {
    linked_levels(design, most, &()).expect("nothing stops it")
}

/// In the coordinates `W` takes the unknowns to, `S` is `C = W S Wᵀ`. On the places of each inverse `X` it
/// has `C X C = C`, as it may be singular, and on each basis it is `I` or, for what that leaves out, 0.
#[rstest]
fn blocks_invert_s(#[values(1, 2, 3, 5, 8)] slopes: usize) {
    let design = chained(40, slopes);
    let linked = linked(&design, DEFAULT_MAX_LINKED);
    assert!(linked.bases.widest > 0);
    let n = design.unknowns().len();
    let mut w = vec![vec![0.0; n]; linked.unknowns.len()];
    (w.iter_mut().zip(&linked.unknowns)).for_each(|(row, &j)| row[j as usize] = 1.0);
    for (slots, basis) in linked.bases.blocks() {
        for (&p, row) in slots.iter().zip(basis.chunks_exact(slots.len())) {
            for (&q, &x) in slots.iter().zip(row) {
                w[p as usize][linked.unknowns[q as usize] as usize] = x;
            }
        }
    }
    // As `S = AᵀA`.
    let a = SystemMatrix::new(&design);
    let image = |row: &Vec<f64>| {
        let mut y = vec![0.0; design.n_obs()];
        a.apply(row, &mut y).expect("the product");
        y
    };
    let aw: Vec<_> = w.iter().map(image).collect();
    let on = |slots: &[u32]| -> Vec<f64> {
        let of = |&p: &u32| {
            let p = &aw[p as usize];
            slots.iter().map(move |&q| (p, q))
        };
        let pairs = slots.iter().flat_map(of);
        pairs.map(|(p, q)| dot(p, &aw[q as usize])).collect()
    };
    for (slots, _) in linked.bases.blocks() {
        for (at, c) in on(slots).iter().enumerate() {
            let unit = f64::from(u8::from(at / slots.len() == at % slots.len()));
            assert!((c - unit).abs() < 1e-6 || *c == 0.0, "{c}");
        }
    }
    for (slots, x) in linked.inverses.blocks() {
        let (c, k) = (on(slots), slots.len());
        let times = |a: &[f64], b: &[f64]| -> Vec<f64> {
            let entry = |pq: usize| (0..k).map(|j| a[pq / k * k + j] * b[j * k + pq % k]).sum();
            (0..k * k).map(entry).collect()
        };
        let most = c.iter().fold(1.0, |most: f64, c| most.max(c.abs()));
        let close = |(a, b): (&f64, &f64)| (a - b).abs() < 1e-6 * most;
        assert!(times(&times(&c, x), &c).iter().zip(&c).all(close));
    }
}

#[test]
fn plain_terms_have_none() {
    assert!(linked(&chained(12, 0), DEFAULT_MAX_LINKED)
        .unknowns
        .is_empty());
}

/// No set is larger than asked for, and at 0 no levels are joined.
#[rstest]
fn sets_are_as_large_as_asked_for(#[values(0, 1, 20, 128)] most: usize) {
    let linked = linked(&chained(40, 2), most);
    // A level alone is 3 wide, and here no joined one is wider than `most`.
    assert!(linked.inverses.widest <= most.max(3));
    assert_eq!(linked.bases.widest == 0, most < 2);
}

fn bits(linked: LinkedLevels) -> impl Eq + std::fmt::Debug + Send {
    let bits = |blocks: &DenseBlocks| -> Vec<(Vec<u32>, Vec<u64>)> {
        let bits = |values: &[f64]| values.iter().map(|x| x.to_bits()).collect();
        blocks
            .blocks()
            .map(|(slots, values)| (slots.to_vec(), bits(values)))
            .collect()
    };
    (bits(&linked.bases), bits(&linked.inverses), linked.unknowns)
}

/// The entries' type is a matter of speed alone.
#[rstest]
fn any_width_finds_what_the_arrays_do(#[values(1, 2, 5)] slopes: usize) {
    let design = chained(40, slopes);
    let general = join::<Vec<f64>>(&Levels::new(&design), DEFAULT_MAX_LINKED, &());
    let general = general.expect("nothing stops it");
    assert!(bits(general) == bits(linked(&design, DEFAULT_MAX_LINKED)));
}

/// Years do not hide a worker from its firms: they have one channel.
#[test]
fn many_levels_of_one_channel_hide_no_link() {
    let design = chained_over(40, 1, CELLS as u32 + 4, |_| 1.0);
    assert!(linked(&design, DEFAULT_MAX_LINKED).bases.widest > 0);
}

/// Where a worker's rows on one firm outweigh its others by far, `S` is rounding in a direction of that
/// firm, and `C` not `I` on it. The basis leaves such a direction out.
#[test]
fn rounding_is_not_inverted() {
    let design = chained_over(40, 1, 0, |i| if i % 5 < 4 { 1e8 } else { 1e-8 });
    on_levels(&design, |blocks, rows| {
        let alone = (0..blocks.len()).filter(|&b| blocks.rank(b) == 2);
        let sets: Vec<_> = alone.map(|b| vec![b]).collect();
        let bases = blocks.bases(rows, &sets, &()).expect("nothing stops it");
        let mut rounding = 0;
        for (set, basis) in sets.iter().zip(bases) {
            let s = gram(&blocks, rows, set);
            for p in (0..2).filter(|p| (s[p * 3] - 1.0).abs() > 0.1) {
                rounding += 1;
                assert!(basis.chunks_exact(2).all(|row| row[p] == 0.0));
            }
        }
        assert!(rounding > 0);
    });
}

/// Stops the call once, at the ask this many others came before.
struct StopAt(AtomicUsize);

impl Interrupt for StopAt {
    fn check(&self) -> ControlFlow<Interruption> {
        match self.0.fetch_sub(1, Relaxed) {
            0 => ControlFlow::Break(Interruption::Deadline),
            _ => ControlFlow::Continue(()),
        }
    }
}

/// At whichever of its asks, though later ones would let it go on.
#[test]
fn a_stop_ends_the_search() {
    let design = chained(12, 1);
    let levels = Levels::new(&design).len();
    for asks in 0.. {
        match linked_levels(&design, DEFAULT_MAX_LINKED, &StopAt(asks.into())) {
            Err(reason) => assert_eq!(reason, Interruption::Deadline),
            // For each level it starts from; and in the second round for more.
            Ok(_) => return assert!(asks > levels, "{asks}"),
        }
    }
}

#[test]
fn linked_levels_do_not_depend_on_the_pool() {
    let design = chained(700, 1);
    inflight::parallel::testing::assert_pool_independent(|| {
        bits(linked(&design, DEFAULT_MAX_LINKED))
    });
}

/// The strength of two levels, as the search gathers it, is that of `S` between them, and a pair it
/// leaves out has less.
#[test]
fn strengths_are_those_of_s() {
    on_levels(&chained(12, 1), |blocks, rows| {
        let reach = Reach::new(rows, &()).expect("nothing stops it");
        let links = reach.links(&blocks).expect("nothing stops it");
        let found: std::collections::HashMap<_, _> =
            links.iter().map(|l| (l.blocks, l.strength)).collect();
        assert!(!found.is_empty());
        let n = blocks.len();
        for (g, h) in (0..n).flat_map(|g| (g + 1..n).map(move |h| (g, h))) {
            let s = gram(&blocks, rows, &[g, h]);
            let k = [s[2], s[3], s[6], s[7]];
            let exact = dot(&k, &k).sqrt();
            match found.get(&[g, h]) {
                Some(k) => assert!((k - exact).abs() < 1e-9, "{g} {h}: {k} {exact}"),
                None => assert!(exact < JOIN + 1e-9, "{g} {h}: {exact}"),
            }
        }
    });
}

/// A block is turned to all its links, whichever of the two looked: outside its first coordinates less than
/// [`JOIN`] of them is left.
#[rstest]
fn a_turn_has_all_links(#[values(usize::MAX, 40)] most_rows: usize) {
    on_levels(&chained(12, 1), |mut blocks, rows| {
        let mut reach = Reach::new(rows, &()).expect("nothing stops it");
        reach.most_rows = most_rows;
        reach.sort(&mut blocks);
        let found = reach.links_and_turns(&blocks);
        let (links, turns) = found.expect("nothing stops it");
        // What `x`, a vector per coordinate of the other block, has outside the linked directions.
        let outside = |turn: &Turn, x: &[f64]| {
            let along = |q: &Vec<f64>| x.chunks_exact(2).map(|x| dot(x, q).powi(2)).sum::<f64>();
            dot(x, x) - turn.basis[..turn.linked].iter().map(along).sum::<f64>()
        };
        let mut left = vec![0.0; blocks.len()];
        for Link { blocks: [a, b], .. } in &links {
            let s = gram(&blocks, rows, &[*a, *b]);
            left[*a] += outside(&turns[*a], &[s[2], s[6], s[3], s[7]]);
            left[*b] += outside(&turns[*b], &[s[2], s[3], s[6], s[7]]);
        }
        assert!(!links.is_empty() && left.iter().all(|left| *left < JOIN * JOIN));
        blocks.turn(turns);
        let of_links = |b: usize| links.iter().any(|link| link.blocks.contains(&b));
        assert!((0..blocks.len()).all(|b| (blocks.linked(b) > 0) == of_links(b)));
    });
}

/// A link is found from one of its blocks at least, in whatever order they are.
#[test]
fn only_links_of_two_long_blocks_are_missed() {
    on_levels(&chained(12, 1), |mut blocks, rows| {
        let mut reach = Reach::new(rows, &()).expect("nothing stops it");
        reach.sort(&mut blocks);
        let mut found = |most_rows: usize| {
            reach.most_rows = most_rows;
            let links = reach.links(&blocks).expect("nothing stops it");
            let mut found: Vec<_> = links.iter().map(|link| link.blocks).collect();
            found.iter_mut().for_each(|blocks| blocks.sort_unstable());
            found.sort_unstable();
            found
        };
        let (all, few, none) = (found(usize::MAX), found(40), found(0));
        let reads = |b: usize| reach.reads(blocks.levels(b));
        assert!(all.iter().flatten().any(|&b| reads(b) > 40));
        let mut expected = all.clone();
        expected.retain(|&[a, b]| reads(a).min(reads(b)) <= 40);
        assert!(few == expected && none.is_empty());
    });
}

/// Whatever is joined, a level's block is the one that has it, and `S` is `I` on it.
#[test]
fn joined_blocks_keep_their_numbers() {
    on_levels(&chained(12, 1), |mut blocks, rows| {
        let sets = [vec![3, 8], vec![1, 4, 6]];
        let bases = blocks.bases(rows, &sets, &()).expect("nothing stops it");
        let n = blocks.len();
        blocks.join(&sets, &bases);
        assert_eq!(blocks.len(), n - 3);
        for b in 0..blocks.len() {
            assert!(blocks.levels(b).iter().all(|&g| blocks.of(g) == b));
            let (s, r) = (gram(&blocks, rows, &[b]), blocks.rank(b));
            let unit = |at: usize| f64::from(u8::from(at / r == at % r));
            assert!((0..r * r).all(|at| (s[at] - unit(at)).abs() < 1e-9));
        }
    });
}

#[test]
fn merging_stops_at_the_cap() {
    let link = |g: usize| Link {
        blocks: [g, g + 1],
        strength: -(g as f64),
    };
    let lengths = |sizes: &[usize]| -> Vec<usize> {
        let groups = merge(sizes, (0..39).map(link).collect(), 16);
        assert_eq!(groups.concat(), (0..40).collect::<Vec<_>>());
        groups.iter().map(Vec::len).collect()
    };
    assert_eq!(lengths(&[1; 41]), [16, 16, 8]);
    assert_eq!(lengths(&[4; 41]), [4; 10]);
}

/// The basis is orthonormal and complete, and its first vectors leave less than `least` of the given ones.
#[test]
fn a_basis_spans_the_vectors_first() {
    let r = 9;
    let vector = |i: usize| (0..r).map(move |j| f64::from(((i * i + 3 * j) % 11) as u32) - 4.0);
    let vectors: Vec<Vec<f64>> = (0..5).map(|i| vector(i).collect()).collect();
    let (mut basis, least) = (Vec::new(), 2.0);
    extend(&mut basis, &vectors.concat(), r, least);
    let first = basis.len();
    assert!((1..=5).contains(&first));
    let left = |x: &Vec<f64>| dot(x, x) - basis.iter().map(|q| dot(x, q).powi(2)).sum::<f64>();
    assert!(vectors.iter().map(left).sum::<f64>() < least * least);
    let unit = (0..r * r).map(|ij| f64::from(u8::from(ij / r == ij % r)));
    extend(&mut basis, &unit.collect::<Vec<_>>(), r, 0.0);
    assert_eq!(basis.len(), r);
    for (i, p) in basis.iter().enumerate() {
        for (j, q) in basis.iter().enumerate() {
            assert!((dot(p, q) - f64::from(u8::from(i == j))).abs() < 1e-12);
        }
    }
}
