//! Streaming STFT of Contract 1 in `PLAN.md`.

use std::f32::consts::PI;
use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub const SAMPLE_RATE: u32 = 48_000;
pub const FRAME: usize = 960;
pub const HOP: usize = 480;
pub const BINS: usize = FRAME / 2 + 1;

pub type Hop = [f32; HOP];

pub struct Stft {
    window: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    forward_scratch: Vec<Complex32>,
    inverse_scratch: Vec<Complex32>,
    /// Last `FRAME` input samples; zeros at stream start are the priming.
    history: Vec<f32>,
    /// Second half of the previous synthesis frame.
    overlap: Hop,
    frame: Vec<f32>,
}

impl Stft {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(FRAME);
        let inverse = planner.plan_fft_inverse(FRAME);
        Self {
            window: (0..FRAME)
                .map(|n| (PI * (n as f32 + 0.5) / FRAME as f32).sin())
                .collect(),
            forward_scratch: forward.make_scratch_vec(),
            inverse_scratch: inverse.make_scratch_vec(),
            forward,
            inverse,
            history: vec![0.0; FRAME],
            overlap: [0.0; HOP],
            frame: vec![0.0; FRAME],
        }
    }

    pub fn analyze(&mut self, input: &Hop, spectrum: &mut [Complex32]) {
        self.history.copy_within(HOP.., 0);
        self.history[FRAME - HOP..].copy_from_slice(input);
        for ((x, &sample), &w) in self.frame.iter_mut().zip(&self.history).zip(&self.window) {
            *x = sample * w;
        }
        self.forward
            .process_with_scratch(&mut self.frame, spectrum, &mut self.forward_scratch)
            .expect("FFT buffers are sized by the plan");
    }

    /// Consumes `spectrum` as scratch space.
    pub fn synthesize(&mut self, spectrum: &mut [Complex32], output: &mut Hop) {
        // A real signal has no imaginary part at DC and Nyquist, and the inverse FFT rejects one.
        spectrum[0].im = 0.0;
        spectrum[BINS - 1].im = 0.0;
        self.inverse
            .process_with_scratch(spectrum, &mut self.frame, &mut self.inverse_scratch)
            .expect("FFT buffers are sized by the plan");
        for (x, &w) in self.frame.iter_mut().zip(&self.window) {
            *x *= w / FRAME as f32;
        }
        let (head, tail) = self.frame.split_at(HOP);
        for ((out, &new), &old) in output.iter_mut().zip(head).zip(&self.overlap) {
            *out = new + old;
        }
        self.overlap.copy_from_slice(tail);
    }
}
