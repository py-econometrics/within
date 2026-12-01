//! The rigid coarse space of `S`. So far the factor of its coarse matrix `S₀`, a sparse PSD matrix
//! with null modes, and its gluing: `e`'s levels and an anchor term's levels joined into rigid
//! components, each component's gauges one coarse column per channel.

#![cfg_attr(
    not(test),
    expect(dead_code, reason = "the rigid coarse space (6c) reads it")
)]

mod factor;
mod glue;
#[cfg(test)]
mod tests;

/// Why the coarse build declines, leaving the map one-level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoarseDecline {
    /// No kept term has `e`'s columns, so none can anchor `e`'s gauges.
    NoAnchorTerm,
    /// The components cover more than half the levels: gluing found nothing rigid.
    NoRigidComponent,
    /// `e` absorbs every gauge: no level touches two components.
    NoLiveColumn,
    /// The levels' blocks of `S₀`, or its factor, would outgrow the observations.
    OverBudget,
    /// `S₀`'s factor is not finite.
    NotFinite,
}

/// Start offsets of `n_keys` runs of keys that arrive grouped, from the key of each item.
fn offsets(n_keys: usize, keys: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut offsets = vec![0usize; n_keys + 1];
    for k in keys {
        offsets[k + 1] += 1;
    }
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
    offsets
}
