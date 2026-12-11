//! Microphone to output device in real time.
//!
//! capture callback -> ring -> processing thread -> ring -> playback callback

mod capture;
mod playback;
mod stats;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use cpal::ErrorKind;
use cpal::traits::StreamTrait;

use crate::devices::{self, Direction};
use crate::pipeline::Denoiser;
use crate::stft::{HOP, SAMPLE_RATE};
use capture::HopReader;
use playback::HopWriter;
use stats::Stats;

const STATUS_INTERVAL: Duration = Duration::from_secs(5);
const CONTROL_INTERVAL: Duration = Duration::from_secs(1);
/// Wake-up bound for the processing thread when the capture callback goes quiet.
const IDLE_WAIT: Duration = Duration::from_millis(100);
/// Capacity of each ring, far above the working fill so only a stall can overflow it.
const RING_SECONDS: f64 = 0.2;

enum Event {
    CtrlC,
    Failed(anyhow::Error),
}

pub fn run(
    model: &Path,
    input: Option<&str>,
    output: &str,
    mix: f32,
    seconds: Option<f64>,
) -> Result<()> {
    let denoiser = Denoiser::load(model, mix)?;
    let input = match input {
        Some(wanted) => devices::find(Direction::Input, wanted)?,
        None => devices::default_microphone()?,
    };
    let output = devices::find(Direction::Output, output)?;
    let input_name = devices::name(&input)?;
    let output_name = devices::name(&output)?;
    let input_config = Direction::Input
        .default_config(&input)
        .with_context(|| format!("cannot query input {input_name:?}"))?;
    let output_config = Direction::Output
        .default_config(&output)
        .with_context(|| format!("cannot query output {output_name:?}"))?;
    println!("input   {input_name} ({})", describe(&input_config));
    println!("output  {output_name} ({})", describe(&output_config));

    let stats = Arc::new(Stats::new());
    let (events, inbox) = mpsc::channel();
    let ctrl_c = events.clone();
    ctrlc::set_handler(move || {
        // The receiver is gone only when `run` is already returning.
        let _ = ctrl_c.send(Event::CtrlC);
    })?;

    let (capture_ring, reader) = capture::channel(input_config.sample_rate())?;
    let (writer, playback_ring) = playback::channel(output_config.sample_rate(), stats.clone())?;
    let stop = Arc::new(AtomicBool::new(false));
    let worker = thread::Builder::new().name("denoise".into()).spawn({
        let (stats, stop, events) = (stats.clone(), stop.clone(), events.clone());
        move || {
            if let Err(error) = denoise_loop(denoiser, reader, writer, &stats, &stop) {
                let _ = events.send(Event::Failed(error));
            }
        }
    })?;

    let outcome = (|| {
        let on_error = |side| stream_error_handler(side, stats.clone(), events.clone());
        let playback_stream =
            playback::open(&output, &output_config, playback_ring, on_error("output"))
                .with_context(|| format!("cannot open output {output_name:?}"))?;
        let capture_stream = capture::open(
            &input,
            &input_config,
            capture_ring,
            worker.thread().clone(),
            stats.clone(),
            on_error("input"),
        )
        .with_context(|| format!("cannot open input {input_name:?}"))?;
        playback_stream.play()?;
        capture_stream.play()?;
        println!("running, Ctrl+C stops");
        let deadline = seconds.map(|seconds| Instant::now() + Duration::from_secs_f64(seconds));
        loop {
            match inbox.recv_timeout(STATUS_INTERVAL) {
                Err(RecvTimeoutError::Timeout) => {
                    println!("{}", stats.status_line());
                    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                        return Ok(());
                    }
                }
                Ok(Event::Failed(error)) => return Err(error),
                Ok(Event::CtrlC) | Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
    })();

    stop.store(true, Relaxed);
    worker.thread().unpark();
    let joined = worker.join();
    outcome?;
    joined.map_err(|_| anyhow!("the processing thread panicked"))?;
    println!("{}", stats.status_line());
    println!("stopped");
    Ok(())
}

fn describe(config: &cpal::SupportedStreamConfig) -> String {
    format!(
        "{} Hz, {} ch, {}",
        config.sample_rate(),
        config.channels(),
        config.sample_format()
    )
}

fn stream_error_handler(
    side: &'static str,
    stats: Arc<Stats>,
    events: Sender<Event>,
) -> impl FnMut(cpal::Error) + Send + 'static {
    move |error| match error.kind() {
        ErrorKind::Xrun => {
            stats.device_xruns.fetch_add(1, Relaxed);
        }
        ErrorKind::RealtimeDenied => eprintln!("warning: {side} thread: {error}"),
        _ => {
            let _ = events.send(Event::Failed(anyhow!("{side} stream failed: {error}")));
        }
    }
}

fn denoise_loop(
    mut denoiser: Denoiser,
    mut reader: HopReader,
    mut writer: HopWriter,
    stats: &Stats,
    stop: &AtomicBool,
) -> Result<()> {
    if let Err(error) =
        audio_thread_priority::promote_current_thread_to_real_time(HOP as u32, SAMPLE_RATE)
    {
        eprintln!("warning: processing thread has no real-time priority: {error}");
    }
    let mut noisy = [0.0; HOP];
    let mut enhanced = [0.0; HOP];
    let mut last_control = Instant::now();
    while !stop.load(Relaxed) {
        while reader.read(&mut noisy)? {
            let start = Instant::now();
            denoiser.process(&noisy, &mut enhanced)?;
            stats.record_frame(start.elapsed());
            writer.write(&enhanced)?;
            stats.record_latency(reader.backlog_seconds(), writer.queued_seconds());
        }
        if last_control.elapsed() >= CONTROL_INTERVAL {
            last_control = Instant::now();
            writer.correct_drift()?;
        }
        thread::park_timeout(IDLE_WAIT);
    }
    Ok(())
}
