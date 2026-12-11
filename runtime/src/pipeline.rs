use std::path::Path;

use anyhow::Result;
use realfft::num_complex::Complex32;

use crate::model::Model;
use crate::stft::{BINS, Hop, Stft};

/// STFT, model and inverse STFT: one hop in, one hop out, delayed by one hop.
pub struct Denoiser {
    stft: Stft,
    model: Model,
    mix: f32,
    noisy: Vec<Complex32>,
    spectrum: Vec<Complex32>,
}

impl Denoiser {
    /// `mix` is the share of the enhanced signal in the output, 0 to 1.
    pub fn load(model: &Path, mix: f32) -> Result<Self> {
        Ok(Self {
            stft: Stft::new(),
            model: Model::load(model)?,
            mix,
            noisy: vec![Complex32::default(); BINS],
            spectrum: vec![Complex32::default(); BINS],
        })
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
