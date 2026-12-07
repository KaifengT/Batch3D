use std::collections::VecDeque;
use std::time::{Duration, Instant};

const WINDOW: Duration = Duration::from_secs(1);
pub(super) const STALL_TIMEOUT: Duration = Duration::from_millis(1200);

pub(super) struct TransferRate {
    samples: VecDeque<(Instant, u64)>,
    bytes_per_second: f64,
}

impl Default for TransferRate {
    fn default() -> Self {
        Self::starting_at(Instant::now())
    }
}

impl TransferRate {
    fn starting_at(start: Instant) -> Self {
        Self {
            samples: VecDeque::from([(start, 0)]),
            bytes_per_second: 0.,
        }
    }

    pub(super) fn record(&mut self, bytes: u64) {
        self.record_at(Instant::now(), bytes);
    }

    fn record_at(&mut self, now: Instant, bytes: u64) {
        if bytes <= self.samples.back().unwrap().1 {
            return;
        }
        // Keep the sample that brackets the start of the window. This also
        // handles slow transfers where a single chunk takes over a second.
        while self
            .samples
            .get(1)
            .is_some_and(|(at, _)| now.duration_since(*at) >= WINDOW)
        {
            self.samples.pop_front();
        }
        let (first, baseline) = self.samples[0];
        let elapsed = now.duration_since(first).as_secs_f64();
        if elapsed > 0. {
            self.bytes_per_second = (bytes - baseline) as f64 / elapsed;
        }
        self.samples.push_back((now, bytes));
    }

    fn stalled(&self, now: Instant) -> bool {
        now.duration_since(self.samples.back().unwrap().0) >= STALL_TIMEOUT
    }

    pub(super) fn clear_if_stalled(&mut self) -> bool {
        self.clear_if_stalled_at(Instant::now())
    }

    fn clear_if_stalled_at(&mut self, now: Instant) -> bool {
        if self.bytes_per_second > 0. && self.stalled(now) {
            self.bytes_per_second = 0.;
            return true;
        }
        false
    }

    pub(super) fn label(&self) -> String {
        format_rate(if self.stalled(Instant::now()) {
            0.
        } else {
            self.bytes_per_second
        })
    }
}

fn format_rate(mut rate: f64) -> String {
    let mut unit = "B/s";
    for next in ["KiB/s", "MiB/s", "GiB/s", "TiB/s"] {
        if rate < 1024. {
            break;
        }
        rate /= 1024.;
        unit = next;
    }
    if rate < 10. && unit != "B/s" {
        format!("{rate:.1} {unit}")
    } else {
        format!("{rate:.0} {unit}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_cumulative_bytes_over_the_recent_window() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut rate = TransferRate::starting_at(start);
        rate.record_at(at(500), 4096);
        rate.record_at(at(1000), 8192);
        assert_eq!(format_rate(rate.bytes_per_second), "8.0 KiB/s");
        rate.record_at(at(1500), 8704);
        rate.record_at(at(2000), 9216);
        assert_eq!(format_rate(rate.bytes_per_second), "1.0 KiB/s");
        rate.record_at(at(2100), 8000);
        assert_eq!(rate.samples.back(), Some(&(at(2000), 9216)));
    }

    #[test]
    fn stall_is_reported_once_and_new_progress_resumes_sampling() {
        let start = Instant::now();
        let mut rate = TransferRate::starting_at(start);
        let first = start + WINDOW;
        rate.record_at(first, 2048);
        rate.record_at(first + STALL_TIMEOUT / 2, 2048);
        assert!(!rate.clear_if_stalled_at(first + STALL_TIMEOUT / 2));
        assert!(rate.clear_if_stalled_at(first + STALL_TIMEOUT));
        assert!(!rate.clear_if_stalled_at(first + STALL_TIMEOUT * 2));
        assert_eq!(format_rate(rate.bytes_per_second), "0 B/s");
        rate.record_at(first + Duration::from_secs(4), 2560);
        assert_eq!(format_rate(rate.bytes_per_second), "128 B/s");
    }
}
