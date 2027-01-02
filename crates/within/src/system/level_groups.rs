//! The kept terms' levels, and what links them: channels of a few levels can cancel in a direction that
//! neither the pairs nor the levels' own blocks see (how-it-works 6.10).
//!
//! Every level is a block with coordinates in which `S` is `I` on it. Two rounds of one step follow: join the
//! blocks most strongly linked, up to a size, and solve `S` on what is joined. The first joins whole levels to
//! larger blocks. The second turns each block's coordinates so that its linked directions come first, and
//! joins only these, to sets of coordinates.

use inflight::{Interrupt, Interruption};
use rayon::prelude::*;

use super::term::TermRow;
use super::ReducedDesign;
use crate::linalg::DenseBlocks;
use blocks::Blocks;
use links::{Link, Reach};
use rows::{Entries, Levels, Rows};

mod blocks;
mod links;
mod rows;
#[cfg(test)]
mod tests;

/// Two blocks are joined from this strength, and a direction of a block is linked from it.
const JOIN: f64 = 0.3;
/// The first round joins at most one level for each this many coordinates a set may have.
const PER_LEVEL: usize = 8;

/// `S`'s approximate inverse `Wᵀ T W` on the `unknowns`. `W` is the `bases`: they take the unknowns of a block
/// that has coordinates in a set to its coordinates, `p` at the place of unknown `p`. `T` is the `inverses`,
/// `S`'s on the unknowns of each other block and on the coordinates of each set, and `I` on the coordinates in
/// none. Where `S` is singular, or rounding, both leave a part out.
#[derive(Default)]
pub(crate) struct LinkedLevels {
    pub(crate) unknowns: Vec<u32>,
    pub(crate) bases: DenseBlocks,
    pub(crate) inverses: DenseBlocks,
}

/// The levels of `design`'s kept terms of several channels, and of others where they are linked: joined whole, at
/// most `most / PER_LEVEL` of them, and then in sets of at most `most` coordinates. Empty if no term, `e` included,
/// has several channels. `interrupt` can end the search.
pub(crate) fn linked_levels(
    design: &ReducedDesign<'_>,
    most: usize,
    interrupt: &dyn Interrupt,
) -> Result<LinkedLevels, Interruption> {
    let levels = Levels::new(design);
    match levels.width() {
        0 | 1 => Ok(LinkedLevels::default()),
        2 => join::<[f64; 2]>(&levels, most, interrupt),
        3 | 4 => join::<[f64; 4]>(&levels, most, interrupt),
        5..=8 => join::<[f64; 8]>(&levels, most, interrupt),
        _ => join::<Vec<f64>>(&levels, most, interrupt),
    }
}

/// Fails once the call is to end.
fn check(interrupt: &dyn Interrupt) -> Result<(), Interruption> {
    interrupt.check().break_value().map_or(Ok(()), Err)
}

/// The two rounds.
fn join<V: Entries>(
    levels: &Levels<'_>,
    most: usize,
    interrupt: &dyn Interrupt,
) -> Result<LinkedLevels, Interruption> {
    let mut blocks = Blocks::<V>::alone(levels, interrupt)?;
    if most == 0 {
        return Ok(LinkedLevels::new(levels, &blocks, Vec::new()));
    }
    let rows = Rows::new(levels, interrupt)?;
    let reach = Reach::new(&rows, interrupt)?;

    reach.sort(&mut blocks);
    let links = reach.links(&blocks)?;
    let sets = merge(&vec![1; blocks.len()], links, most / PER_LEVEL);
    let bases = blocks.bases(&rows, &sets, interrupt)?;
    blocks.join(&sets, &bases);

    reach.sort(&mut blocks);
    let (links, turns) = reach.links_and_turns(&blocks)?;
    blocks.turn(turns);
    let linked: Vec<usize> = (0..blocks.len()).map(|b| blocks.linked(b)).collect();
    let sets = merge(&linked, links, most);
    let bases = blocks.bases(&rows, &sets, interrupt)?;
    Ok(LinkedLevels::new(
        levels,
        &blocks,
        sets.into_iter().zip(bases).collect(),
    ))
}

impl LinkedLevels {
    /// `blocks`, and `sets` of them with the basis of each on their linked coordinates.
    fn new<V: Entries>(
        levels: &Levels<'_>,
        blocks: &Blocks<V>,
        sets: Vec<(Vec<usize>, Vec<f64>)>,
    ) -> Self {
        let mut in_set = vec![false; blocks.len()];
        let members = sets.iter().flat_map(|(set, _)| set);
        members.for_each(|&b| in_set[b] = true);

        let to_u32 = |k: usize| u32::try_from(k).expect("the DOF space fits u32");
        let (mut out, mut starts) = (Self::default(), Vec::new());
        for (b, in_set) in in_set.into_iter().enumerate() {
            let (of_b, start) = (blocks.levels(b), out.unknowns.len());
            starts.push(start);
            if !in_set && of_b.len() == 1 && levels.term(of_b[0]).block.width() == 1 {
                continue;
            }
            let live = |&g: &usize| levels.live(g).map(move |(c, j)| (g, c, j));
            let live: Vec<_> = of_b.iter().flat_map(live).collect();
            if live.is_empty() {
                continue;
            }
            out.unknowns.extend(live.iter().map(|&(.., j)| to_u32(j)));
            let mut rows = Vec::new();
            for p in 0..blocks.rank(b) {
                rows.extend(live.iter().map(|&(g, c, _)| blocks.map(g)[p].as_ref()[c]));
            }
            let slots: Vec<u32> = (start..out.unknowns.len()).map(to_u32).collect();
            if in_set {
                rows.resize(live.len() * live.len(), 0.0);
                out.bases.push(&slots, &rows)
            } else {
                out.inverses.push(&slots, &square(&rows, live.len()))
            }
            .expect("a block is square");
        }
        let solved = |(set, basis): (Vec<usize>, Vec<f64>)| {
            let slots = set
                .iter()
                .flat_map(|&b| (starts[b]..).take(blocks.linked(b)));
            let slots: Vec<u32> = slots.map(to_u32).collect();
            let inverse = square(&basis, slots.len());
            (slots, inverse)
        };
        let solved: Vec<_> = sets.into_par_iter().map(solved).collect();
        for (slots, inverse) in solved {
            (out.inverses.push(&slots, &inverse)).expect("a set is square");
        }
        out
    }
}

/// `RᵀR`, `rows` being `R`'s of `n`.
fn square(rows: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for row in rows.chunks_exact(n) {
        for (out, a) in out.chunks_exact_mut(n).zip(row) {
            out.iter_mut().zip(row).for_each(|(out, b)| *out += a * b);
        }
    }
    out
}

/// Joins what has `sizes` by its `links`, the strongest first, while a group's sizes add up to at most
/// `most`. What has size 0 joins nothing.
fn merge(sizes: &[usize], mut links: Vec<Link>, most: usize) -> Vec<Vec<usize>> {
    links.retain(|link| link.blocks.iter().all(|&b| sizes[b] > 0));
    links.par_sort_unstable_by(|a, b| {
        (b.strength.total_cmp(&a.strength)).then(a.blocks.cmp(&b.blocks))
    });
    let mut of = vec![usize::MAX; sizes.len()];
    let mut groups = Vec::<(usize, Vec<usize>)>::new();
    for Link { blocks, .. } in links {
        let [a, b] = blocks.map(|g| {
            if of[g] == usize::MAX {
                of[g] = groups.len();
                groups.push((sizes[g], vec![g]));
            }
            of[g]
        });
        if a != b && groups[a].0 + groups[b].0 <= most {
            let (size, joined) = std::mem::take(&mut groups[b]);
            joined.iter().for_each(|&g| of[g] = a);
            groups[a].0 += size;
            groups[a].1.extend(joined);
        }
    }
    let groups = groups.into_iter().map(|(_, group)| group);
    groups.filter(|group| group.len() > 1).collect()
}
