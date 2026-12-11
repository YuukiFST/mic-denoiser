use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::thread::Thread;

use anyhow::Result;
use rtrb::{Consumer, Producer, RingBuffer};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Async, FixedAsync, Resampler};

use super::playback::sinc_parameters;
use super::stats::{Stats, ns_after};
use super::{HOP, RING_SECONDS, SAMPLE_RATE};
use crate::stft::Hop;

/// Processing-thread end of the capture ring: hands out 48 kHz hops.
pub struct HopReader {
    ring: Consumer<f32>,
    device_rate: u32,
    resampler: Option<Async<f32>>,
    raw: Vec<f32>,
}

pub fn channel(device_rate: u32) -> Result<(Producer<f32>, HopReader)> {
    let (producer, ring) = RingBuffer::new((device_rate as f64 * RING_SECONDS) as usize);
    let resampler = if device_rate == SAMPLE_RATE {
        None
    } else {
        Some(Async::new_sinc(
            SAMPLE_RATE as f64 / device_rate as f64,
            1.0,
            &sinc_parameters(),
            HOP,
            1,
            FixedAsync::Output,
        )?)
    };
    let raw_len = resampler.as_ref().map_or(HOP, |r| r.input_frames_max());
    let reader = HopReader {
        ring,
        device_rate,
        resampler,
        raw: vec![0.0; raw_len],
    };
    Ok((producer, reader))
}

impl HopReader {
    /// Fills `hop` and returns true, or returns false while too little audio is waiting.
    pub fn read(&mut self, hop: &mut Hop) -> Result<bool> {
        let Some(resampler) = &mut self.resampler else {
            return Ok(self.ring.pop_entire_slice(hop).is_ok());
        };
        let needed = resampler.input_frames_next();
        if self.ring.pop_entire_slice(&mut self.raw[..needed]).is_err() {
            return Ok(false);
        }
        let input = InterleavedSlice::new(&self.raw[..needed], 1, needed)?;
        let mut output = InterleavedSlice::new_mut(&mut hop[..], 1, HOP)?;
        resampler.process_into_buffer(&input, &mut output, None)?;
        Ok(true)
    }

    /// Captured audio not yet in a hop, including what the resampler holds back.
    pub fn backlog_seconds(&self) -> f64 {
        let resampler_delay = self.resampler.as_ref().map_or(0, |r| r.output_delay());
        self.ring.slots() as f64 / self.device_rate as f64
            + resampler_delay as f64 / SAMPLE_RATE as f64
    }
}

/// Capture callback: mixes the device's channels to mono and wakes the processing thread.
pub fn on_audio(
    mut ring: Producer<f32>,
    device_rate: u32,
    worker: Thread,
    stats: Arc<Stats>,
) -> impl FnMut(&[f32], usize, i64) + Send + 'static {
    move |samples, channels, recorded_ns| {
        let frames = samples.len() / channels;
        let accepted = frames.min(ring.slots());
        let mono = samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32);
        if let Ok(chunk) = ring.write_chunk_uninit(accepted) {
            chunk.fill_from_iter(mono);
        }
        let lost = (frames - accepted) as u64;
        stats.overrun_samples.fetch_add(lost, Relaxed);
        let until = ns_after(recorded_ns, accepted, device_rate);
        stats.captured_until_ns.store(until, Relaxed);
        worker.unpark();
    }
}
