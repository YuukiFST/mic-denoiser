use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};

use crate::pipeline::Denoiser;
use crate::stft::HOP;

const FRAMES: usize = 5_000;
const WARMUP_FRAMES: usize = 100;

pub fn run(model: &Path) -> Result<()> {
    let mut denoiser = Denoiser::load(model, 1.0)?;
    let mut noise = Noise(0x9E37_79B9);
    let mut input = [0.0; HOP];
    let mut output = [0.0; HOP];
    let mut micros = Vec::with_capacity(FRAMES);
    for frame in 0..WARMUP_FRAMES + FRAMES {
        input.fill_with(|| noise.next());
        let start = Instant::now();
        denoiser.process(&input, &mut output)?;
        if frame >= WARMUP_FRAMES {
            micros.push(start.elapsed().as_secs_f64() * 1e6);
        }
    }
    micros.sort_by(f64::total_cmp);
    let memory = memory_stats::memory_stats().context("cannot read process memory")?;
    println!("frames            {FRAMES}");
    println!("median per frame  {:.1} us", micros[FRAMES / 2]);
    println!("p99 per frame     {:.1} us", micros[FRAMES * 99 / 100]);
    println!(
        "resident memory   {:.1} MB",
        memory.physical_mem as f64 / 1e6
    );
    Ok(())
}

/// Xorshift white noise at about -20 dBFS.
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 as f32 / u32::MAX as f32 - 0.5) * 0.35
    }
}
