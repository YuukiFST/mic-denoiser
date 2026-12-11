use std::path::Path;

use anyhow::Result;
use realfft::num_complex::Complex32;

use crate::model::{self, Model};
use crate::stft::{BINS, Hop, SAMPLE_RATE, Stft};

/// STFT, model and inverse STFT: one hop in, one hop out, delayed by the window overlap.
pub struct Denoiser {
    stft: Stft,
    overlap: usize,
    model: Model,
    mix: f32,
    noisy: Vec<Complex32>,
    spectrum: Vec<Complex32>,
}

impl Denoiser {
    /// `mix` is the share of the enhanced signal in the output, 0 to 1.
    pub fn load(model: &Path, mix: f32) -> Result<Self> {
        let overlap = model::stft_overlap(model)?;
        Ok(Self {
            stft: Stft::new(overlap),
            overlap,
            model: Model::load(model)?,
            mix,
            noisy: vec![Complex32::default(); BINS],
            spectrum: vec![Complex32::default(); BINS],
        })
    }

    /// How far the output of `process` lags its input.
    pub fn delay_seconds(&self) -> f64 {
        self.overlap as f64 / SAMPLE_RATE as f64
    }

    pub fn process(&mut self, input: &Hop, output: &mut Hop) -> Result<()> {
        self.stft.analyze(input, &mut self.noisy);
        self.spectrum.copy_from_slice(&self.noisy);
        self.model.enhance(&mut self.spectrum)?;
        if self.mix < 1.0 {
            for (bin, noisy) in self.spectrum.iter_mut().zip(&self.noisy) {
                *bin = *bin * self.mix + noisy * (1.0 - self.mix);
            }
        }
        self.stft.synthesize(&mut self.spectrum, output);
        Ok(())
    }
}
