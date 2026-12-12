//! A call's thread budget: the rayon pool it runs on.
//!
//! Mirrors `crates/within-py/src/budget.rs`, with two differences R needs.
//! A call without `threads` runs on a pool sized by `WITHINR_NUM_THREADS`,
//! one thread by default (CRAN allows two cores), never on Rayon's global
//! pool. And the cache is per process: a `fork()`ed child
//! (`parallel::mclapply()`) inherits the parent's pools but none of their
//! worker threads, so a job sent there would wait forever.
//!
//! Not an extendr concern: extendr has no threading model, it only requires
//! that R's API is called from the main thread. Nothing here calls R from a
//! worker.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use extendr_api::prelude::*;
use rayon::ThreadPool;

use crate::convert::{err, optional, runtime_err, scalar_f64, Result};

/// One pool per thread count, built on a call's first use and kept for the
/// process `pid`. Pools are leaked, never dropped: dropping one inherited
/// across a fork would signal threads that do not exist in the child.
struct Pools {
    pid: u32,
    by_count: BTreeMap<usize, &'static ThreadPool>,
}

static POOLS: Mutex<Pools> = Mutex::new(Pools {
    pid: 0,
    by_count: BTreeMap::new(),
});

/// Worker count from `WITHINR_NUM_THREADS`; one if it is unset or empty.
fn default_threads() -> Result<usize> {
    let value = std::env::var("WITHINR_NUM_THREADS").unwrap_or_default();
    if value.trim().is_empty() {
        // Adaptive can create a second, equally sized isolation pool.
        // One worker here bounds the combined pools to CRAN's two cores.
        return Ok(1);
    }
    value
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            err(format!(
                "WITHINR_NUM_THREADS must be a positive integer, got \"{value}\""
            ))
        })
}

/// The R `threads` argument: a whole number of at least one.
fn requested_threads(threads: &Robj) -> Result<usize> {
    let value = scalar_f64(threads, "threads")?;
    if value.fract() != 0.0 || value < 1.0 {
        return Err(err(format!("`threads` must be at least 1; got {value}")));
    }
    Ok(value.min(f64::from(i32::MAX)) as usize)
}

/// The pool a call runs on.
#[derive(Clone, Copy)]
pub(crate) struct ThreadBudget(&'static ThreadPool);

impl ThreadBudget {
    /// `threads` is the R argument: `NULL` for the default count. A count
    /// above the available parallelism runs on that many, which bounds the cache.
    pub(crate) fn new(threads: &Robj) -> Result<Self> {
        let threads = match optional(threads, requested_threads)? {
            Some(threads) => threads,
            None => default_threads()?,
        };
        let max = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = threads.min(max);
        // Calls arrive on the single R thread, so the lock is never contended.
        let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);
        let pid = std::process::id();
        if pools.pid != pid {
            pools.pid = pid;
            pools.by_count.clear();
        }
        if let Some(&pool) = pools.by_count.get(&threads) {
            return Ok(Self(pool));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| runtime_err(format!("thread pool build failed: {e}")))?;
        let pool: &'static ThreadPool = Box::leak(Box::new(pool));
        pools.by_count.insert(threads, pool);
        Ok(Self(pool))
    }

    /// Only native Rust work runs in the pool. R allocations and conversions
    /// must remain on the calling R thread.
    pub(crate) fn run<R: Send>(self, f: impl FnOnce() -> R + Send) -> R {
        self.0.install(f)
    }
}
