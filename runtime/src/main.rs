mod accel;
mod bench;
mod devices;
mod model;
mod offline;
mod pipeline;
mod realtime;
mod recycle;
mod stft;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[global_allocator]
static ALLOCATOR: recycle::Recycler = recycle::Recycler;

#[derive(Parser)]
#[command(version, about = "Real-time microphone noise suppressor")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List input and output devices with their default formats
    Devices,
    /// Denoise a 48 kHz mono wav file through the streaming pipeline
    Process {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        model: PathBuf,
    },
    /// Denoise the microphone into an output device until Ctrl+C
    Run {
        #[arg(long)]
        model: PathBuf,
        /// Input device name, or a unique part of it [default: the only real microphone, or
        /// the Windows default among several]
        #[arg(long)]
        input: Option<String>,
        /// Output device name, or a unique part of it
        #[arg(long, default_value = "Voicemeeter Input")]
        output: String,
        /// Share of the enhanced signal, 0 (original) to 1 (fully enhanced)
        #[arg(long, default_value_t = 1.0, value_parser = parse_mix)]
        mix: f32,
        /// Stop after this many seconds, rounded up to the 5 s status interval [default: run
        /// until Ctrl+C]
        #[arg(long)]
        seconds: Option<f64>,
    },
    /// Time the pipeline on noise and report resident memory
    Bench {
        #[arg(long)]
        model: PathBuf,
    },
}

fn parse_mix(text: &str) -> Result<f32, String> {
    match text.parse::<f32>() {
        Ok(mix) if (0.0..=1.0).contains(&mix) => Ok(mix),
        _ => Err("expected a number from 0 to 1".into()),
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Devices => devices::list(),
        Command::Process {
            input,
            output,
            model,
        } => offline::process(&input, &output, &model),
        Command::Run {
            model,
            input,
            output,
            mix,
            seconds,
        } => realtime::run(&model, input.as_deref(), &output, mix, seconds),
        Command::Bench { model } => bench::run(&model),
    }
}
