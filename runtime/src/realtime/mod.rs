//! Microphone to output device in real time.
//!
//! capture callback -> ring -> processing thread -> ring -> playback callback

mod capture;
mod playback;
mod stats;
mod wasapi;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};

use crate::devices::{self, Direction};
use crate::pipeline::Denoiser;
use crate::stft::{HOP, SAMPLE_RATE};
use capture::HopReader;
use playback::HopWriter;
use stats::Stats;
use wasapi::Fault;

const STATUS_INTERVAL: Duration = Duration::from_secs(5);
const CONTROL_INTERVAL: Duration = Duration::from_secs(1);
/// Wake-up bound for the processing thread when the capture callback goes quiet.
const IDLE_WAIT: Duration = Duration::from_millis(100);
/// Frames of silence the model processes before the devices open.
const WARMUP_FRAMES: usize = 10;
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
    let (writer, mut playback_ring) =
        playback::channel(output_config.sample_rate(), stats.clone())?;
    let stop = Arc::new(AtomicBool::new(false));
    let (warm, warmed) = mpsc::channel::<()>();
    let worker = thread::Builder::new().name("denoise".into()).spawn({
        let (stats, stop, events) = (stats.clone(), stop.clone(), events.clone());
        move || {
            if let Err(error) = denoise_loop(denoiser, reader, writer, &stats, &stop, warm) {
                let _ = events.send(Event::Failed(error));
            }
        }
    })?;

    // The sender is dropped once the model is warm, or when it failed and sent an event.
    let _ = warmed.recv();

    let outcome = (|| {
        let on_fault = |side| fault_handler(side, stats.clone(), events.clone());
        let on_request = move |samples: &mut [f32], channels, heard_ns| {
            playback_ring.play(samples, channels, heard_ns)
        };
        let playback_stream = wasapi::playback(&output, on_request, on_fault("output"))
            .with_context(|| format!("cannot open output {output_name:?}"))?;
        let on_audio = capture::on_audio(
            capture_ring,
            input_config.sample_rate(),
            worker.thread().clone(),
            stats.clone(),
        );
        let capture_stream = wasapi::capture(&input, on_audio, on_fault("input"))
            .with_context(|| format!("cannot open input {input_name:?}"))?;
        println!(
            "device periods: input {:.1} ms, output {:.1} ms",
            capture_stream.period_ms(),
            playback_stream.period_ms()
        );
        println!("running, Ctrl+C stops");
        let deadline = seconds.map(|seconds| Instant::now() + Duration::from_secs_f64(seconds));
        let outcome = loop {
            match inbox.recv_timeout(STATUS_INTERVAL) {
                Err(RecvTimeoutError::Timeout) => {
                    println!("{}", stats.status_line());
                    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                        break Ok(());
                    }
                }
                Ok(Event::Failed(error)) => break Err(error),
                Ok(Event::CtrlC) | Err(RecvTimeoutError::Disconnected) => break Ok(()),
            }
        };
        // Before the streams close one after the other, which starves or floods the rings.
        if outcome.is_ok() {
            println!("{}", stats.status_line());
        }
        outcome
    })();

    stop.store(true, Relaxed);
    worker.thread().unpark();
    let joined = worker.join();
    outcome?;
    joined.map_err(|_| anyhow!("the processing thread panicked"))?;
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

fn fault_handler(
    side: &'static str,
    stats: Arc<Stats>,
    events: Sender<Event>,
) -> impl FnMut(Fault) + Send + 'static {
    move |fault| match fault {
        Fault::Gap => {
            stats.device_xruns.fetch_add(1, Relaxed);
        }
        Fault::NotRealTime(error) => eprintln!("warning: {side} thread: {error}"),
        Fault::Failed(error) => {
            let _ = events.send(Event::Failed(
                error.context(format!("{side} stream failed")),
            ));
        }
    }
}

fn denoise_loop(
    mut denoiser: Denoiser,
    mut reader: HopReader,
    mut writer: HopWriter,
    stats: &Stats,
    stop: &AtomicBool,
    warm: Sender<()>,
) -> Result<()> {
    if let Err(error) =
        audio_thread_priority::promote_current_thread_to_real_time(HOP as u32, SAMPLE_RATE)
    {
        eprintln!("warning: processing thread has no real-time priority: {error}");
    }
    let mut noisy = [0.0; HOP];
    let mut enhanced = [0.0; HOP];
    // The first frames can take seconds on a busy machine, so they run before the devices do.
    for _ in 0..WARMUP_FRAMES {
        denoiser.process(&noisy, &mut enhanced)?;
    }
    drop(warm);
    let mut last_control = Instant::now();
    while !stop.load(Relaxed) {
        while reader.read(&mut noisy)? {
            let start = Instant::now();
            denoiser.process(&noisy, &mut enhanced)?;
            stats.record_frame(start.elapsed());
            writer.write(&enhanced)?;
            stats.record_latency(
                reader.backlog_seconds(),
                denoiser.delay_seconds(),
                writer.queued_seconds(),
            );
        }
        if last_control.elapsed() >= CONTROL_INTERVAL {
            last_control = Instant::now();
            writer.correct_drift()?;
        }
        thread::park_timeout(IDLE_WAIT);
    }
    Ok(())
}
