//! What each part of a call took, heard over its [`Control`](inflight::Control).

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use inflight::{Closed, Listen, Opened, Reports};

use crate::Step;

/// The time each part of the calls a [`Timer`] heard took; zero where a part did not run.
///
/// Columns that run at once count once. Parts hold others, so they do not add up to `total`:
/// `setup` holds `design` and `diagonal` or `schwarz`; `solve` holds `rhs`, `lsmr`, `fit` and
/// `escalation`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timings {
    /// Any call running: a one-shot solve, a [`Solver`](crate::Solver)'s setup or its solves.
    pub total: Duration,
    /// The design built and reduced, and its first preconditioner.
    pub setup: Duration,
    /// The design built from the caller's columns; zero where the caller hands over a built one.
    pub design: Duration,
    /// Diagonal preconditioners built.
    pub diagonal: Duration,
    /// Schwarz preconditioners built, in a setup or an escalation.
    pub schwarz: Duration,
    /// Solves, their escalations included.
    pub solve: Duration,
    /// Right-hand sides checked, weighted and reduced to the system LSMR iterates on.
    pub rhs: Duration,
    /// LSMR.
    pub lsmr: Duration,
    /// Coefficients and demeaned responses read off LSMR's solutions.
    pub fit: Duration,
    /// Solves that stalled building the next preconditioner.
    pub escalation: Duration,
}

/// A [`Control`](inflight::Control)'s listener that times what it hears. Its
/// [`timings`](Self::timings) can be read at any time, a call still running or stopped included,
/// and sum over every call.
///
/// ```
/// use within::{solve_with, LsmrOptions, Timer};
///
/// let categories = ndarray::Array2::<u32>::zeros((100, 2));
/// let timer = Timer::default();
/// let control = inflight::Control::listening(&timer);
/// solve_with(categories.view(), &[0.0; 100], None, &LsmrOptions::default(), None, control)?;
/// let timings = timer.timings();
/// assert!(timings.setup + timings.solve <= timings.total);
/// # Ok::<(), within::WithinError>(())
/// ```
#[derive(Debug, Default)]
pub struct Timer(Mutex<Clocks>);

#[derive(Debug, Default)]
struct Clocks {
    /// Runs while any scope does.
    total: Clock,
    /// By scope name.
    parts: Vec<(&'static str, Clock)>,
}

/// Runs while at least one of the scopes that started it does.
#[derive(Debug, Default)]
struct Clock {
    running: usize,
    since: Option<Instant>,
    spent: Duration,
}

impl Clock {
    fn start(&mut self, now: Instant) {
        self.running += 1;
        self.since.get_or_insert(now);
    }

    fn stop(&mut self, now: Instant) {
        self.running -= 1;
        if self.running == 0 {
            self.spent = self.read(now);
            self.since = None;
        }
    }

    fn read(&self, now: Instant) -> Duration {
        self.spent + self.since.map_or(Duration::ZERO, |since| now - since)
    }
}

impl Timer {
    /// The clocks, and a time read under their lock, so no clock started after it.
    fn clocks(&self) -> (MutexGuard<'_, Clocks>, Instant) {
        let clocks = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        (clocks, Instant::now())
    }

    /// What each part took so far.
    pub fn timings(&self) -> Timings {
        let (clocks, now) = self.clocks();
        let part = |name| {
            let clock = clocks.parts.iter().find(|(part, _)| *part == name);
            clock.map_or(Duration::ZERO, |(_, clock)| clock.read(now))
        };
        Timings {
            total: clocks.total.read(now),
            setup: part("setup"),
            design: part("design"),
            diagonal: part("diagonal"),
            schwarz: part("schwarz"),
            solve: part("solve"),
            rhs: part("rhs"),
            lsmr: part("lsmr"),
            fit: part("fit"),
            escalation: part("escalation"),
        }
    }
}

impl Listen<Step> for Timer {
    fn open(&self, scope: &Step) -> Opened<'_, Step> {
        if matches!(scope, Step::Build(_)) {
            return Opened::Skip;
        }
        let (name, (mut clocks, now)) = (scope.name(), self.clocks());
        clocks.total.start(now);
        match clocks.parts.iter_mut().find(|(part, _)| *part == name) {
            Some((_, clock)) => clock.start(now),
            None => {
                let mut clock = Clock::default();
                clock.start(now);
                clocks.parts.push((name, clock));
            }
        }
        Opened::Same
    }

    fn closed(&self, closed: Closed) {
        let (mut clocks, now) = self.clocks();
        clocks.total.stop(now);
        let mut parts = clocks.parts.iter_mut();
        if let Some((_, clock)) = parts.find(|(part, _)| *part == closed.name) {
            clock.stop(now);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inflight::Ended;

    #[test]
    fn scopes_of_a_name_that_overlap_count_once_and_a_running_one_counts_so_far() {
        let timer = Timer::default();
        let pause = || std::thread::sleep(Duration::from_millis(5));
        let open = || drop(timer.open(&Step::Rhs { columns: 1 }));
        let close = || {
            timer.closed(Closed {
                name: "rhs",
                ended: Ended::Completed,
                elapsed: Duration::ZERO,
            });
        };
        let began = Instant::now();
        open();
        open();
        pause();
        close();
        let running = timer.timings().rhs;
        assert!(running >= Duration::from_millis(5));
        pause();
        close();
        let done = timer.timings();
        assert!(done.rhs >= running + Duration::from_millis(5));
        assert!(done.rhs <= began.elapsed(), "counted once");
        pause();
        assert_eq!(timer.timings(), done, "nothing runs");
        let only = Timings {
            total: done.rhs,
            rhs: done.rhs,
            ..Timings::default()
        };
        assert_eq!(done, only);
    }
}
