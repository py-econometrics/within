//! The rigid coarse space of `S`. So far the factor of its coarse matrix `S₀`: a sparse PSD matrix
//! with null modes.

#![cfg_attr(
    not(test),
    expect(dead_code, reason = "the rigid coarse space (6c) reads it")
)]

mod factor;
#[cfg(test)]
mod tests;

/// Why the coarse build declines, leaving the map one-level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoarseDecline {
    /// `S₀`'s factor would outgrow the observations.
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
