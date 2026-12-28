//! What each part of a call took, heard over its [`Control`](inflight::Control).

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use inflight::{Closed, Listen, Opened, Reports};

use crate::Step;

/// The time each part of the calls it hears took, by [`Step`] name: the time at least one scope of
/// that name ran, so columns that run at once count once. Parts hold others (`within` holds
/// `setup` and `solve`), so they do not add up to the call. A factorization's own stages are left
/// out. It can be read at any time, a call still running or stopped included, and sums over every
/// call it hears.
///
/// ```
/// use within::{solve_with, LsmrOptions, Timings};
///
/// let categories = ndarray::Array2::<u32>::zeros((100, 2));
/// let timings = Timings::default();
/// let control = inflight::Control::listening(&timings);
/// solve_with(categories.view(), &[0.0; 100], None, &LsmrOptions::default(), None, control)?;
/// assert!(timings.get("solve") <= timings.get("within"));
/// # Ok::<(), within::WithinError>(())
/// ```
#[derive(Debug, Default)]
pub struct Timings(Mutex<Vec<Part>>);

#[derive(Debug)]
struct Part {
    name: &'static str,
    running: usize,
    since: Instant,
    spent: Duration,
}

impl Part {
    fn total(&self) -> Duration {
        match self.running {
            0 => self.spent,
            _ => self.spent + self.since.elapsed(),
        }
    }
}

impl Timings {
    fn parts(&self) -> MutexGuard<'_, Vec<Part>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Each part's name and time, in the order the parts first started.
    pub fn totals(&self) -> Vec<(&'static str, Duration)> {
        let parts = self.parts();
        parts.iter().map(|part| (part.name, part.total())).collect()
    }

    /// The time of the part `name`; `None` where none has started.
    pub fn get(&self, name: &str) -> Option<Duration> {
        let parts = self.parts();
        parts.iter().find(|p| p.name == name).map(Part::total)
    }
}

impl Listen<Step> for Timings {
    fn open(&self, scope: &Step) -> Opened<'_, Step> {
        if matches!(scope, Step::Build(_)) {
            return Opened::Skip;
        }
        let (name, mut parts) = (scope.name(), self.parts());
        let now = Instant::now();
        match parts.iter_mut().find(|part| part.name == name) {
            Some(part) => {
                if part.running == 0 {
                    part.since = now;
                }
                part.running += 1;
            }
            None => parts.push(Part {
                name,
                running: 1,
                since: now,
                spent: Duration::ZERO,
            }),
        }
        Opened::Same
    }

    fn closed(&self, closed: Closed) {
        let mut parts = self.parts();
        if let Some(part) = parts.iter_mut().find(|part| part.name == closed.name) {
            part.running -= 1;
            if part.running == 0 {
                part.spent += part.since.elapsed();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inflight::Ended;

    fn close(timings: &Timings, name: &'static str) {
        timings.closed(Closed {
            name,
            ended: Ended::Completed,
            elapsed: Duration::ZERO,
        });
    }

    #[test]
    fn scopes_of_a_name_that_overlap_count_once_and_a_running_one_counts_so_far() {
        let timings = Timings::default();
        let pause = || std::thread::sleep(Duration::from_millis(5));
        let began = Instant::now();
        let _ = timings.open(&Step::Column { index: 0 });
        let _ = timings.open(&Step::Column { index: 1 });
        pause();
        close(&timings, "column");
        let running = timings.get("column").expect("started");
        assert!(running >= Duration::from_millis(5));
        pause();
        close(&timings, "column");
        let done = timings.get("column").expect("started");
        assert!(done >= running + Duration::from_millis(5));
        assert!(done <= began.elapsed(), "counted once");
        pause();
        assert_eq!(timings.totals(), [("column", done)], "nothing runs");
        assert_eq!(timings.get("lsmr"), None);
    }
}
