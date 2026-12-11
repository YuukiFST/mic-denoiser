//! Streaming STFT of Contract 1 in `PLAN.md`.

use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub const SAMPLE_RATE: u32 = 48_000;
pub const FRAME: usize = 960;
pub const HOP: usize = 480;
pub const BINS: usize = FRAME / 2 + 1;

pub type Hop = [f32; HOP];

pub struct Stft {
    analysis_window: Vec<f32>,
    /// Covers the last `HOP` + overlap samples of a frame; the rest of the frame is unused.
    synthesis_window: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    forward_scratch: Vec<Complex32>,
    inverse_scratch: Vec<Complex32>,
    /// Last `FRAME` input samples; zeros at stream start are the priming.
    history: Vec<f32>,
    /// End of the previous synthesis frame, which fades out under the next one.
    tail: Vec<f32>,
    frame: Vec<f32>,
}

impl Stft {
    /// `overlap`, 1 to `HOP`, is the number of samples two output frames share and the delay from
    /// input to output.
    pub fn new(overlap: usize) -> Self {
        let (analysis_window, synthesis_window) = windows(overlap);
        let mut planner = RealFftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(FRAME);
        let inverse = planner.plan_fft_inverse(FRAME);
        Self {
            analysis_window,
            synthesis_window,
            forward_scratch: forward.make_scratch_vec(),
            inverse_scratch: inverse.make_scratch_vec(),
            forward,
            inverse,
            history: vec![0.0; FRAME],
            tail: vec![0.0; overlap],
            frame: vec![0.0; FRAME],
        }
    }

    pub fn analyze(&mut self, input: &Hop, spectrum: &mut [Complex32]) {
        self.history.copy_within(HOP.., 0);
        self.history[FRAME - HOP..].copy_from_slice(input);
        let windowed = self.history.iter().zip(&self.analysis_window);
        for (x, (&sample, &w)) in self.frame.iter_mut().zip(windowed) {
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
        let support = &mut self.frame[FRAME - self.synthesis_window.len()..];
        for (x, &w) in support.iter_mut().zip(&self.synthesis_window) {
            *x *= w / FRAME as f32;
        }
        let (head, tail) = support.split_at(HOP);
        output.copy_from_slice(head);
        for (out, &old) in output.iter_mut().zip(&self.tail) {
            *out += old;
        }
        self.tail.copy_from_slice(tail);
    }
}

/// Analysis and synthesis windows; their product is flat with squared-sine edges, so copies one
/// `HOP` apart sum to 1.
fn windows(overlap: usize) -> (Vec<f32>, Vec<f32>) {
    let rise = |n: usize, length: usize| (FRAC_PI_2 * (n as f64 + 0.5) / length as f64).sin();
    let analysis: Vec<f64> = (0..FRAME - overlap)
        .map(|n| rise(n, FRAME - overlap))
        .chain((0..overlap).rev().map(|n| rise(n, overlap)))
        .collect();
    let edge = (0..overlap).map(|n| rise(n, overlap).powi(2));
    let product = edge
        .clone()
        .chain(std::iter::repeat_n(1.0, HOP - overlap))
        .chain(edge.rev());
    let synthesis = product
        .zip(&analysis[FRAME - HOP - overlap..])
        .map(|(p, a)| (p / a) as f32)
        .collect();
    (analysis.iter().map(|&a| a as f32).collect(), synthesis)
}
