//! A call's thread budget: the rayon pool it runs on.

use std::collections::BTreeMap;
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::IntoPyDict;
use rayon::ThreadPool;

use crate::convert::runtime_err;

/// One pool per thread count, built on a call's first use and kept for the process. Count 0 is
/// Rayon's default.
static POOLS: Mutex<BTreeMap<usize, &'static ThreadPool>> = Mutex::new(BTreeMap::new());

/// Whether this process is a forked child, where the global pool may have lost its threads.
static FORKED: AtomicBool = AtomicBool::new(false);

/// A forked child inherits the pools but not their threads, so it starts without any.
#[pyfunction]
fn forget_inherited_pools() {
    FORKED.store(true, Ordering::Relaxed);
    POOLS.lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// Has Python call [`forget_inherited_pools`] in every forked child.
pub(crate) fn register_fork_hook(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let os = m.py().import("os")?;
    if os.hasattr("register_at_fork")? {
        let hook = wrap_pyfunction!(forget_inherited_pools, m)?;
        let kwargs = [("after_in_child", hook)].into_py_dict(m.py())?;
        os.call_method("register_at_fork", (), Some(&kwargs))?;
    }
    Ok(())
}

/// Whether rayon's global pool runs, started here on the first ask: rayon panics where the OS refuses its threads.
fn global_pool_runs() -> bool {
    static RUNS: OnceLock<bool> = OnceLock::new();
    *RUNS.get_or_init(|| match rayon::ThreadPoolBuilder::new().build_global() {
        Ok(()) => true,
        // A failed spawn has a source, a pool already started has none.
        Err(error) => error.source().is_none(),
    })
}

/// The pool a call runs on: the pool it is called from, or the cached pool of the caller's count.
#[derive(Clone, Copy)]
pub(crate) struct ThreadBudget(Option<&'static ThreadPool>);

impl ThreadBudget {
    /// A count above the available parallelism runs on that many, which bounds the cache.
    pub(crate) fn new(threads: Option<isize>) -> PyResult<Self> {
        let threads = match threads {
            None if !FORKED.load(Ordering::Relaxed) && global_pool_runs() => return Ok(Self(None)),
            // Rayon starts its global pool once, so a forked child, or a process the OS refused it, runs on one like it.
            None => 0,
            Some(threads) => {
                let max = std::thread::available_parallelism().map_or(1, usize::from);
                usize::try_from(threads)
                    .ok()
                    .filter(|&t| t >= 1)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!("threads must be at least 1; got {threads}"))
                    })?
                    .min(max)
            }
        };
        let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&pool) = pools.get(&threads) {
            return Ok(Self(Some(pool)));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(runtime_err)?;
        let pool: &'static ThreadPool = Box::leak(Box::new(pool));
        pools.insert(threads, pool);
        Ok(Self(Some(pool)))
    }

    /// Runs `f` on the pool, detached from the interpreter.
    pub(crate) fn run<R: Send>(self, py: Python<'_>, f: impl FnOnce() -> R + Send) -> R {
        py.detach(|| self.install(f))
    }

    /// As [`run`](Self::run), from a thread already detached.
    pub(crate) fn install<R: Send>(self, f: impl FnOnce() -> R + Send) -> R {
        match self.0 {
            None => f(),
            Some(pool) => pool.install(f),
        }
    }
}
