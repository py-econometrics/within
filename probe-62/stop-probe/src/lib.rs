//! Prototype for inflight#62 only. A safe point checks one process-wide inflight token through
//! `&dyn Interrupt` behind a latch, as `inflight::Scope::check` does; on an interruption it
//! records where it saw it and unwinds with [`Stopped`], standing in for a `Result` carried out
//! with `?`. With tracing on, every point records (thread, instant, label).

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use inflight::{Deadline, Flag, Interrupt, Interruption};

/// The payload a stopped call unwinds with.
pub struct Stopped;

static FLAG: Flag = Flag::new();
// The token the points check: the flag alone, or (deadline, flag) as within-py's `Limits` pair.
static TOKEN: OnceLock<Box<dyn Interrupt + Send + Sync>> = OnceLock::new();
// One run's latch, as a call's: set at the first interruption seen.
static LATCH: Mutex<Option<(Instant, &'static str)>> = Mutex::new(None);
static LATCHED: AtomicBool = AtomicBool::new(false);
static TRACE: AtomicBool = AtomicBool::new(false);
static POINTS: AtomicU64 = AtomicU64::new(0);
static COUNT: AtomicBool = AtomicBool::new(false);
static LOG: Mutex<Vec<(u64, Instant, &'static str)>> = Mutex::new(Vec::new());

/// Chooses the token: `pair` checks a far deadline then the flag, as a Python call with
/// `timeout=` does; else the flag alone. Call once, before any point.
pub fn install(pair: bool) {
    let token: Box<dyn Interrupt + Send + Sync> = match pair {
        true => Box::new((
            Deadline::after(std::time::Duration::from_secs(1 << 30)),
            &FLAG,
        )),
        false => Box::new(&FLAG),
    };
    let _ = TOKEN.set(token);
}

/// Checks `deadline` (none: never) then the flag, as a Python call with `timeout=` does. Call
/// once, before any point.
pub fn install_deadline(deadline: Option<Instant>) {
    let deadline = deadline.map_or(
        Deadline::after(std::time::Duration::from_secs(1 << 30)),
        Deadline::at,
    );
    let _ = TOKEN.set(Box::new((deadline, &FLAG)));
}

/// Raises the flag: every later point unwinds.
pub fn raise() {
    FLAG.raise(Interruption::Requested);
}

/// Where and when the first point saw the interruption.
pub fn seen() -> Option<(Instant, &'static str)> {
    *LATCH.lock().unwrap()
}

/// Turns tracing on or off.
pub fn trace(on: bool) {
    TRACE.store(on, Ordering::SeqCst);
}

/// Turns counting on or off.
pub fn count(on: bool) {
    COUNT.store(on, Ordering::SeqCst);
}

/// Points passed while counting.
pub fn points() -> u64 {
    POINTS.load(Ordering::SeqCst)
}

/// The trace so far, emptied.
pub fn take_trace() -> Vec<(u64, Instant, &'static str)> {
    std::mem::take(&mut *LOG.lock().unwrap())
}

fn thread_key() -> u64 {
    thread_local!(static KEY: u64 = {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        NEXT.fetch_add(1, Ordering::Relaxed)
    });
    KEY.with(|k| *k)
}

/// A safe point named `label`.
#[inline]
pub fn point(label: &'static str) {
    if TRACE.load(Ordering::Relaxed) {
        LOG.lock()
            .unwrap()
            .push((thread_key(), Instant::now(), label));
    }
    if COUNT.load(Ordering::Relaxed) {
        POINTS.fetch_add(1, Ordering::Relaxed);
    }
    if LATCHED.load(Ordering::Acquire) {
        std::panic::resume_unwind(Box::new(Stopped));
    }
    let token: &dyn Interrupt = match TOKEN.get() {
        Some(token) => &**token,
        None => &(),
    };
    if let ControlFlow::Break(_) = token.check() {
        stop(label);
    }
}

#[cold]
#[inline(never)]
fn stop(label: &'static str) -> ! {
    let now = Instant::now();
    {
        let mut latch = LATCH.lock().unwrap();
        if latch.is_none() {
            *latch = Some((now, label));
        }
    }
    LATCHED.store(true, Ordering::Release);
    std::panic::resume_unwind(Box::new(Stopped))
}
