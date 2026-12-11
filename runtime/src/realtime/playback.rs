//! Playback side: output resampling, clock-drift correction and the output callback.
//!
//! Both devices move audio in periods of about one hop, on clocks that slide against each other.
//! The playback callback measures its margin: samples left in the ring beyond the request, plus
//! what the processing thread has produced since its last write. Keeping the worst margin at one
//! hop plus `JITTER_MS` means the next hop arrives in time at any phase between the two devices.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};
use std::time::Instant;

use anyhow::{Result, bail};
use cpal::traits::DeviceTrait;
use cpal::{
    Device, FromSample, SampleFormat, SizedSample, Stream, StreamInstant, SupportedStreamConfig,
};
use rtrb::{Consumer, Producer, RingBuffer};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Async, FixedAsync, Resampler, SincInterpolationParameters, Slip, WindowFunction};

use super::stats::{Stats, ns_after};
use super::{HOP, RING_SECONDS, SAMPLE_RATE};
use crate::stft::Hop;

/// Scheduling jitter the buffer absorbs on top of one hop.
const JITTER_MS: f64 = 4.0;
/// Margin error that needs no correction.
const DEADBAND_MS: f64 = 1.0;
/// Excess that is cut at once instead of being consumed by stretching.
const DISCARD_MS: f64 = 20.0;
/// Time constant of the stretching, and its inaudible speed limit.
const CORRECTION_SECONDS: f64 = 4.0;
const MAX_STRETCH: f64 = 0.002;

/// No callback has measured a margin since the last correction.
const NO_MARGIN: i64 = i64::MAX;

/// What the playback callback and the processing thread tell each other.
struct Link {
    epoch: Instant,
    last_write_ns: AtomicI64,
    worst_margin: AtomicI64,
    target_margin: i64,
    hop_frames: f64,
    device_rate: f64,
}

impl Link {
    fn margin(&self, queued: usize, requested: usize) -> i64 {
        let since_write = self.epoch.elapsed().as_nanos() as i64 - self.last_write_ns.load(Relaxed);
        let produced = since_write as f64 / 1e9 * self.device_rate;
        queued as i64 - requested as i64 + produced.clamp(0.0, self.hop_frames) as i64
    }
}

/// Processing-thread end of the playback ring: accepts 48 kHz hops.
pub struct HopWriter {
    ring: Producer<f32>,
    resampler: Box<dyn Resampler<f32>>,
    resampled: Vec<f32>,
    link: Arc<Link>,
    stats: Arc<Stats>,
    stretch: f64,
    inserted: f64,
    removed: f64,
    to_discard: usize,
}

/// Playback-callback end of the ring.
pub struct PlaybackRing {
    ring: Consumer<f32>,
    link: Arc<Link>,
    stats: Arc<Stats>,
    /// Silence plays until the ring holds the target margin, at start and after an underrun.
    filled: bool,
}

pub fn sinc_parameters() -> SincInterpolationParameters {
    SincInterpolationParameters::new(128, WindowFunction::BlackmanHarris2)
}

pub fn channel(device_rate: u32, stats: Arc<Stats>) -> Result<(HopWriter, PlaybackRing)> {
    let rate = device_rate as f64;
    let (producer, consumer) = RingBuffer::new((rate * RING_SECONDS) as usize);
    let resampler: Box<dyn Resampler<f32>> = if device_rate == SAMPLE_RATE {
        Box::new(Slip::new(HOP, 1, FixedAsync::Input)?)
    } else {
        Box::new(Async::new_sinc(
            rate / SAMPLE_RATE as f64,
            1.0 + 2.0 * MAX_STRETCH,
            &sinc_parameters(),
            HOP,
            1,
            FixedAsync::Input,
        )?)
    };
    let hop_frames = HOP as f64 * rate / SAMPLE_RATE as f64;
    let link = Arc::new(Link {
        epoch: Instant::now(),
        last_write_ns: AtomicI64::new(0),
        worst_margin: AtomicI64::new(NO_MARGIN),
        target_margin: (hop_frames + JITTER_MS / 1e3 * rate) as i64,
        hop_frames,
        device_rate: rate,
    });
    let writer = HopWriter {
        ring: producer,
        resampled: vec![0.0; resampler.output_frames_max()],
        resampler,
        link: link.clone(),
        stats: stats.clone(),
        stretch: 1.0,
        inserted: 0.0,
        removed: 0.0,
        to_discard: 0,
    };
    let ring = PlaybackRing {
        ring: consumer,
        link,
        stats,
        filled: false,
    };
    Ok((writer, ring))
}

impl HopWriter {
    pub fn write(&mut self, hop: &Hop) -> Result<()> {
        let input = InterleavedSlice::new(&hop[..], 1, HOP)?;
        let capacity = self.resampled.len();
        let mut output = InterleavedSlice::new_mut(&mut self.resampled[..], 1, capacity)?;
        let (_, frames) = self
            .resampler
            .process_into_buffer(&input, &mut output, None)?;
        self.count_stretch();

        if self.to_discard >= frames {
            self.to_discard -= frames;
            let discarded = &self.stats.discarded_samples;
            discarded.fetch_add(frames as u64, Relaxed);
            return Ok(());
        }
        if self
            .ring
            .push_entire_slice(&self.resampled[..frames])
            .is_err()
        {
            self.stats.overrun_samples.fetch_add(frames as u64, Relaxed);
        }
        let now = self.link.epoch.elapsed().as_nanos() as i64;
        self.link.last_write_ns.store(now, Relaxed);
        Ok(())
    }

    /// Audio waiting for the playback callback, including what the resampler holds back.
    pub fn queued_seconds(&self) -> f64 {
        let queued = self.ring.buffer().capacity() - self.ring.slots();
        (queued + self.resampler.output_delay()) as f64 / self.link.device_rate
    }

    /// Steers the worst margin since the last call back to its target.
    pub fn correct_drift(&mut self) -> Result<()> {
        let worst = self.link.worst_margin.swap(NO_MARGIN, Relaxed);
        if worst == NO_MARGIN {
            return Ok(());
        }
        let excess = (worst - self.link.target_margin) as f64 / self.link.device_rate;
        if excess > DISCARD_MS / 1e3 {
            self.to_discard = (excess * self.link.device_rate) as usize;
        }
        self.stretch = if excess.abs() < DEADBAND_MS / 1e3 {
            1.0
        } else {
            1.0 - (excess / CORRECTION_SECONDS).clamp(-MAX_STRETCH, MAX_STRETCH)
        };
        if let Some(adjustable) = self.resampler.as_adjustable() {
            adjustable.set_resample_ratio_relative(self.stretch, false)?;
        }
        Ok(())
    }

    fn count_stretch(&mut self) {
        let change = (self.stretch - 1.0) * self.link.hop_frames;
        self.inserted += change.max(0.0);
        self.removed += (-change).max(0.0);
        let Stats {
            drift_inserted,
            drift_removed,
            ..
        } = &*self.stats;
        drift_inserted.store(self.inserted as u64, Relaxed);
        drift_removed.store(self.removed as u64, Relaxed);
    }
}

impl PlaybackRing {
    /// Fills one device buffer, whose first frame is heard at `playback`.
    pub fn play<T>(&mut self, samples: &mut [T], channels: usize, playback: StreamInstant)
    where
        T: SizedSample + FromSample<f32>,
    {
        let requested = samples.len() / channels;
        let queued = self.ring.slots();
        let margin = self.link.margin(queued, requested);
        self.filled = self.filled || margin >= self.link.target_margin;
        let mut played = 0;
        if self.filled {
            self.link.worst_margin.fetch_min(margin, Relaxed);
            played = requested.min(queued);
            if played < requested {
                self.stats.underruns.fetch_add(1, Relaxed);
                self.filled = false;
            }
        }
        let (audible, silent) = samples.split_at_mut(played * channels);
        if let Ok(chunk) = self.ring.read_chunk(played) {
            for (frame, sample) in audible.chunks_exact_mut(channels).zip(chunk) {
                frame.fill(T::from_sample(sample));
            }
        }
        silent.fill(T::EQUILIBRIUM);
        let next = ns_after(playback, requested, self.link.device_rate as u32);
        self.stats.next_playback_ns.store(next, Relaxed);
    }
}

pub fn open(
    device: &Device,
    config: &SupportedStreamConfig,
    ring: PlaybackRing,
    on_error: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<Stream> {
    macro_rules! open_as {
        ($sample:ty) => {
            build::<$sample>(device, config, ring, on_error)
        };
    }
    match config.sample_format() {
        SampleFormat::F32 => open_as!(f32),
        SampleFormat::I16 => open_as!(i16),
        SampleFormat::I24 => open_as!(cpal::I24),
        SampleFormat::I32 => open_as!(i32),
        other => bail!("sample format {other} is not supported"),
    }
}

fn build<T>(
    device: &Device,
    config: &SupportedStreamConfig,
    mut ring: PlaybackRing,
    on_error: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels() as usize;
    let on_audio = move |samples: &mut [T], info: &cpal::OutputCallbackInfo| {
        ring.play(samples, channels, info.timestamp().playback);
    };
    Ok(device.build_output_stream((*config).into(), on_audio, on_error, None)?)
}
