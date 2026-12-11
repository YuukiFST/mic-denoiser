use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use cpal::StreamInstant;

use crate::stft::{HOP, SAMPLE_RATE};

/// Lock-free counters shared by the callbacks, the processing thread and the status line.
///
/// Counts are totals since start; the `interval_*` fields restart at every status line.
pub struct Stats {
    pub underruns: AtomicU64,
    pub overrun_samples: AtomicU64,
    pub device_xruns: AtomicU64,
    pub drift_inserted: AtomicU64,
    pub drift_removed: AtomicU64,
    pub discarded_samples: AtomicU64,
    /// Stream-clock time at which the newest captured sample was recorded.
    pub captured_until_ns: AtomicI64,
    /// Stream-clock time at which the next sample taken from the playback ring will be heard.
    pub next_playback_ns: AtomicI64,
    interval_frames: AtomicU64,
    interval_frame_ns: AtomicU64,
    interval_worst_ns: AtomicU64,
    interval_latency_ns: AtomicI64,
}

impl Stats {
    pub fn new() -> Self {
        Self {
            underruns: AtomicU64::new(0),
            overrun_samples: AtomicU64::new(0),
            device_xruns: AtomicU64::new(0),
            drift_inserted: AtomicU64::new(0),
            drift_removed: AtomicU64::new(0),
            discarded_samples: AtomicU64::new(0),
            captured_until_ns: AtomicI64::new(0),
            next_playback_ns: AtomicI64::new(0),
            interval_frames: AtomicU64::new(0),
            interval_frame_ns: AtomicU64::new(0),
            interval_worst_ns: AtomicU64::new(0),
            interval_latency_ns: AtomicI64::new(0),
        }
    }

    pub fn record_frame(&self, elapsed: Duration) {
        let nanos = elapsed.as_nanos() as u64;
        self.interval_frames.fetch_add(1, Relaxed);
        self.interval_frame_ns.fetch_add(nanos, Relaxed);
        self.interval_worst_ns.fetch_max(nanos, Relaxed);
    }

    /// Microphone-to-output delay of the hop just written, from the devices' own timestamps.
    ///
    /// `unread` is captured audio still waiting, `queued` is audio waiting for playback.
    pub fn record_latency(&self, unread: f64, queued: f64) {
        let overlap_add_delay = HOP as f64 / SAMPLE_RATE as f64;
        let span = self.next_playback_ns.load(Relaxed) - self.captured_until_ns.load(Relaxed);
        let waiting = ((unread + queued + overlap_add_delay) * 1e9) as i64;
        self.interval_latency_ns.fetch_add(span + waiting, Relaxed);
    }

    pub fn status_line(&self) -> String {
        let frames = self.interval_frames.swap(0, Relaxed);
        let per_frame = |total: f64| total / frames.max(1) as f64 / 1e6;
        let average = per_frame(self.interval_frame_ns.swap(0, Relaxed) as f64);
        let latency = per_frame(self.interval_latency_ns.swap(0, Relaxed) as f64);
        let worst = self.interval_worst_ns.swap(0, Relaxed) as f64 / 1e6;
        format!(
            "frames {frames} | avg {average:.3} ms, worst {worst:.3} ms | latency {latency:.1} ms | \
             underruns {} | overruns {} samples | device xruns {} | drift +{}/-{} samples | \
             discarded {} samples",
            self.underruns.load(Relaxed),
            self.overrun_samples.load(Relaxed),
            self.device_xruns.load(Relaxed),
            self.drift_inserted.load(Relaxed),
            self.drift_removed.load(Relaxed),
            self.discarded_samples.load(Relaxed),
        )
    }
}

/// The time `frames` samples after `start`, in nanoseconds of the stream clock.
pub fn ns_after(start: StreamInstant, frames: usize, sample_rate: u32) -> i64 {
    start.as_nanos() as i64 + (frames as f64 / sample_rate as f64 * 1e9) as i64
}
