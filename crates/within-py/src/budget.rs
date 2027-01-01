//! A call's thread budget: the rayon pool it runs on.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::ThreadPool;

use crate::convert::runtime_err;

/// One idle pool per process and thread count, kept for a later call; count 0 is Rayon's default.
///
/// No two running calls share a pool, nor Rayon's global one: a worker that waits takes any job of its
/// pool, even another whole call, and has to finish it first (#842). A forked child inherits pools
/// without their threads, so it takes none of its parent's.
static IDLE: Mutex<BTreeMap<(u32, usize), Arc<ThreadPool>>> = Mutex::new(BTreeMap::new());

fn idle() -> MutexGuard<'static, BTreeMap<(u32, usize), Arc<ThreadPool>>> {
    IDLE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The pool a call runs on, its own until this drops.
pub(crate) struct ThreadBudget {
    pool: Arc<ThreadPool>,
    /// The process that started the pool, and the count asked for.
    key: (u32, usize),
}

impl ThreadBudget {
    /// A count above the available parallelism runs on that many, none on Rayon's default.
    pub(crate) fn new(threads: Option<isize>) -> PyResult<Self> {
        let threads = match threads {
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
        let key = (std::process::id(), threads);
        let kept = idle().remove(&key);
        let pool = match kept {
            Some(pool) => pool,
            None => rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map(Arc::new)
                .map_err(runtime_err)?,
        };
        Ok(Self { pool, key })
    }

    /// Runs `f` on the pool, detached from the interpreter.
    pub(crate) fn run<R: Send>(&self, py: Python<'_>, f: impl FnOnce() -> R + Send) -> R {
        py.detach(|| self.install(f))
    }

    /// As [`run`](Self::run), from a thread already detached.
    pub(crate) fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.install(f)
    }
}

impl Drop for ThreadBudget {
    fn drop(&mut self) {
        let pool = Arc::clone(&self.pool);
        if self.key.0 == std::process::id() {
            idle().entry(self.key).or_insert(pool);
        } else {
            // A log handler forked during the call, and this is the child. Not dropped, which takes
            // the pool's locks: its threads may have held them at the fork.
            std::mem::forget(pool);
        }
    }
}
