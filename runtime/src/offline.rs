use std::path::Path;

use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

use crate::pipeline::Denoiser;
use crate::stft::{HOP, SAMPLE_RATE};

/// Writes as many samples as it reads; the output lags the input by the window overlap.
pub fn process(input: &Path, output: &Path, model: &Path) -> Result<()> {
    let mut samples =
        read_wav(input).with_context(|| format!("cannot read {}", input.display()))?;
    let length = samples.len();
    samples.resize(length.next_multiple_of(HOP), 0.0);

    let mut denoiser = Denoiser::load(model, 1.0)?;
    let mut enhanced = [0.0; HOP];
    for hop in samples.as_chunks_mut::<HOP>().0 {
        denoiser.process(hop, &mut enhanced)?;
        *hop = enhanced;
    }
    write_wav(output, &samples[..length])
        .with_context(|| format!("cannot write {}", output.display()))
}

fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    ensure!(
        spec.sample_rate == SAMPLE_RATE && spec.channels == 1,
        "expected {SAMPLE_RATE} Hz mono, got {} Hz with {} channels",
        spec.sample_rate,
        spec.channels
    );
    let samples: hound::Result<Vec<f32>> = match spec.sample_format {
        SampleFormat::Float => reader.samples::<f32>().collect(),
        SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            let integers = reader.samples::<i32>();
            integers.map(|s| s.map(|v| v as f32 * scale)).collect()
        }
    };
    Ok(samples?)
}

fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &sample in samples {
        writer.write_sample(sample)?;
    }
    Ok(writer.finalize()?)
}
