//! Stride-1 convolutions with three taps by Winograd's F(2,3): four products over the channels
//! give two neighbouring outputs, where the direct form takes six.
//!
//! With `d` the padded input from position `2t`, the kernel `g` of one output and one channel
//! becomes `U = [g0, (g0 + g1 + g2) / 2, (g0 - g1 + g2) / 2, g2]`, pair `t` of one channel
//! becomes `V = [d0 - d2, d1 + d2, d2 - d1, d1 - d3]`, and with `M_j = U_j x V_j` summed over the
//! channels, `y[2t] = M0 + M1 + M2` and `y[2t + 1] = M1 - M2 - M3`.
//!
//! `M_j` is computed transposed, a row per pair and the outputs along the lanes, because the
//! model's pairs come in multiples of six and its outputs in multiples of sixteen, so the tiles
//! fit without padding. It is computed for one panel of outputs at a time and turned into those
//! outputs while it is in the L1 cache: the even and odd outputs of four pairs, eight rows of
//! eight outputs, transpose into eight neighbouring values of eight outputs.

use std::arch::x86_64::*;
use std::cell::RefCell;
use std::sync::Arc;

use tract_onnx::tract_core::internal::*;

use super::kernels::{self, LANE, Tile};
use super::layout::pack;
use super::linear::{Bias, Linear, Right, floats};

/// Outputs in a panel of the kernels: the lanes of a product tile.
const PANEL: usize = 2 * LANE;
/// Pairs in a product tile.
const TILE_ROWS: usize = 6;
/// Pairs turned into outputs at a time.
const PAIRS: usize = LANE / 2;

thread_local! {
    /// Padded input, `V` and one panel of `M` of the op being evaluated; it grows on the first
    /// frame only.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Built only by `from_linear`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Winograd {
    /// A multiple of `LANE`.
    pub outputs: usize,
    pub channels: usize,
    pub length: usize,
    pub pad_before: usize,
    /// A multiple of `LANE`.
    pub columns: usize,
    /// `U_0` to `U_3`, each in panels of `PANEL` outputs stored channel after channel.
    pub kernels: Arc<Tensor>,
    pub bias: Arc<Tensor>,
    /// The last input is added to the output.
    pub residual: bool,
    /// `k * PANEL`: where channel `k` starts in a panel of the kernels.
    pub offsets: Vec<usize>,
    pub output_shape: TVec<usize>,
}

/// The op for the convolution of `linear`, three taps at a stride of one with `kernel` in
/// `[outputs, channels, 3]` order, or `linear` itself when its shapes do not fit.
pub fn from_linear(linear: Linear, kernel: &[f32]) -> TractResult<Box<dyn TypedOp>> {
    let (Right::Windows(windows), Some(Bias::PerRow(bias))) = (&linear.right, &linear.bias) else {
        return Ok(Box::new(linear));
    };
    let (outputs, channels) = (linear.rows, windows.channels);
    if !outputs.is_multiple_of(LANE) || !linear.columns.is_multiple_of(LANE) {
        return Ok(Box::new(linear));
    }
    let at = |output: usize, channel: usize| &kernel[(output * channels + channel) * 3..][..3];
    let transforms: [fn(&[f32]) -> f32; 4] = [
        |g| g[0],
        |g| (g[0] + g[1] + g[2]) / 2.0,
        |g| (g[0] - g[1] + g[2]) / 2.0,
        |g| g[2],
    ];
    let inner: Vec<usize> = (0..channels).collect();
    let mut kernels = Vec::new();
    for transform in transforms {
        let matrix: Vec<f32> = (0..outputs * channels)
            .map(|k| transform(at(k / channels, k % channels)))
            .collect();
        kernels.extend_from_slice(floats(&pack(&matrix, outputs, channels, &inner, PANEL)?)?);
    }
    Ok(Box::new(Winograd {
        outputs,
        channels,
        length: windows.length,
        pad_before: windows.pad_before,
        columns: linear.columns,
        kernels: tensor1(&kernels).into_arc_tensor(),
        bias: bias.clone(),
        residual: linear.residual,
        offsets: (0..channels).map(|k| k * PANEL).collect(),
        output_shape: linear.output_shape,
    }))
}

impl Op for Winograd {
    fn name(&self) -> StaticName {
        "Winograd".into()
    }

    op_as_typed_op!();
}

impl TypedOp for Winograd {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output_shape)))
    }

    as_op!();
}

impl EvalOp for Winograd {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = floats(&inputs[0])?;
        let residual = match self.residual {
            true => Some(floats(inputs.get(1).context("missing residual")?)?),
            false => None,
        };
        let kernels = floats(&self.kernels)?;
        let bias = floats(&self.bias)?;
        ensure!(input.len() == self.channels * self.length && bias.len() == self.outputs);
        ensure!(residual.is_none_or(|residual| residual.len() == self.outputs * self.columns));
        ensure!(kernels.len() == 4 * self.width() * self.channels);
        ensure!(self.offsets.len() == self.channels);

        // SAFETY: `transform_output` writes every value, a panel at a time.
        let mut output = unsafe { Tensor::uninitialized::<f32>(&self.output_shape)? };
        let mut view = output.try_as_plain_ram_mut()?;
        let values = view.as_slice_mut::<f32>()?;
        ensure!(values.len() == self.outputs * self.columns);
        let padded = self.channels * (2 * self.stride() + 2);
        let transformed = 4 * self.channels * self.stride();
        let products = 4 * self.pairs() * PANEL;
        SCRATCH.with_borrow_mut(|scratch| {
            scratch.resize(scratch.len().max(padded + transformed + products), 0.0);
            let (padded, rest) = scratch.split_at_mut(padded);
            let (transformed, rest) = rest.split_at_mut(transformed);
            let products = &mut rest[..products];
            // SAFETY: the op exists only on CPUs with AVX2 and FMA.
            unsafe { self.transform_input(input, padded, transformed) };
            for panel in (0..self.outputs).step_by(PANEL) {
                self.multiply(kernels, transformed, panel, products);
                // SAFETY: as above.
                unsafe { self.transform_output(products, panel, bias, residual, values) };
            }
        });
        Ok(tvec!(output.into_tvalue()))
    }
}

impl Winograd {
    /// Output pairs, a multiple of `PAIRS` since the columns are a multiple of `LANE`.
    fn pairs(&self) -> usize {
        self.columns / 2
    }

    /// Values in a row of `V_j`: the pairs, rounded up to whole lanes.
    fn stride(&self) -> usize {
        self.pairs().next_multiple_of(LANE)
    }

    /// The outputs, rounded up to whole panels.
    fn width(&self) -> usize {
        self.outputs.next_multiple_of(PANEL)
    }

    /// `V_0` to `V_3`, each `channels` rows of `stride` values. Every channel is padded before
    /// the first is transformed: a load from a row just stored at another offset waits until
    /// the store has left the core.
    #[target_feature(enable = "avx2,fma")]
    fn transform_input(&self, input: &[f32], padded: &mut [f32], transformed: &mut [f32]) {
        let (stride, size) = (self.stride(), self.channels * self.stride());
        let row = 2 * stride + 2;
        assert!(transformed.len() >= 4 * size && padded.len() == self.channels * row);
        let values = self.pad_before..self.pad_before + self.length;
        padded.fill(0.0);
        for (input, padded) in input
            .chunks_exact(self.length)
            .zip(padded.chunks_exact_mut(row))
        {
            padded[values.clone()].copy_from_slice(input);
        }
        for (channel, padded) in padded.chunks_exact(row).enumerate() {
            let at = channel * stride;
            // SAFETY: inside `transformed`, checked above.
            let to = unsafe {
                let base = transformed.as_mut_ptr();
                [
                    base.add(at),
                    base.add(size + at),
                    base.add(2 * size + at),
                    base.add(3 * size + at),
                ]
            };
            // SAFETY: `padded` holds `2 * stride + 2` values and each `V_j` row `stride`; the op
            // exists only on CPUs with AVX2 and FMA.
            unsafe { pairs_of(padded, stride, to) };
        }
    }

    /// The panel of each `M_j` transposed from output `panel` on, into `products`: `pairs` rows
    /// of `PANEL` values per `j`.
    fn multiply(&self, kernels: &[f32], transformed: &[f32], panel: usize, products: &mut [f32]) {
        let stride = self.stride();
        let kernel_size = self.width() * self.channels;
        let (input_size, product_size) = (self.channels * stride, self.pairs() * PANEL);
        for j in 0..4 {
            let u = &kernels[j * kernel_size + panel * self.channels..][..PANEL * self.channels];
            let v = &transformed[j * input_size..][..input_size];
            let m = &mut products[j * product_size..][..product_size];
            for row in (0..self.pairs()).step_by(TILE_ROWS) {
                let tile = Tile {
                    k: 0..self.channels,
                    a: v[row..].as_ptr(),
                    a_row: 1,
                    a_step: stride,
                    b: u.as_ptr(),
                    offsets: &self.offsets,
                    c: m[row * PANEL..].as_mut_ptr(),
                    c_row: PANEL,
                    accumulate: false,
                };
                let rows = TILE_ROWS.min(self.pairs() - row);
                // SAFETY: `v` holds `channels` rows of `stride` values, `u` a panel of `channels`
                // rows of `PANEL` values, `m` `pairs` rows of `PANEL` values, and `eval` checks
                // that `offsets` has `channels` entries. The op exists only on CPUs with AVX2 and
                // FMA.
                unsafe { kernels::run_tile(rows, PANEL / LANE, &tile) };
            }
        }
    }

    /// The outputs of one panel of `M_j`: `bias`, plus `residual`, plus `M0 + M1 + M2` at even
    /// positions and `M1 - M2 - M3` at odd ones.
    #[target_feature(enable = "avx2,fma")]
    fn transform_output(
        &self,
        products: &[f32],
        panel: usize,
        bias: &[f32],
        residual: Option<&[f32]>,
        output: &mut [f32],
    ) {
        let (pairs, columns) = (self.pairs(), self.columns);
        let size = pairs * PANEL;
        assert!(products.len() >= 4 * size && pairs.is_multiple_of(PAIRS));
        assert!(bias.len() == self.outputs && output.len() == self.outputs * columns);
        assert!(residual.is_none_or(|residual| residual.len() == output.len()));
        let m = products.as_ptr();
        for first in (panel..self.outputs.min(panel + PANEL)).step_by(LANE) {
            // SAFETY: a lane of `bias`, which holds `outputs` values.
            let bias = unsafe { _mm256_loadu_ps(bias[first..first + LANE].as_ptr()) };
            for pair in (0..pairs).step_by(PAIRS) {
                let mut rows = [_mm256_setzero_ps(); LANE];
                for i in 0..PAIRS {
                    let at = m.wrapping_add((pair + i) * PANEL + first - panel);
                    // SAFETY: `pair + i < pairs` and `first - panel + LANE <= PANEL`, so every
                    // load lies inside `products`, checked above.
                    let (m0, m1, m2, m3) = unsafe {
                        (
                            _mm256_loadu_ps(at),
                            _mm256_loadu_ps(at.add(size)),
                            _mm256_loadu_ps(at.add(2 * size)),
                            _mm256_loadu_ps(at.add(3 * size)),
                        )
                    };
                    let shared = _mm256_add_ps(m1, bias);
                    rows[2 * i] = _mm256_add_ps(_mm256_add_ps(m0, m2), shared);
                    rows[2 * i + 1] = _mm256_sub_ps(_mm256_sub_ps(shared, m2), m3);
                }
                for (i, mut value) in transpose(rows).into_iter().enumerate() {
                    let at = (first + i) * columns + 2 * pair;
                    // SAFETY: `first + i < outputs` and `2 * pair + LANE <= columns`, inside
                    // `output` and `residual`, checked above.
                    unsafe {
                        if let Some(residual) = residual {
                            value =
                                _mm256_add_ps(value, _mm256_loadu_ps(residual.as_ptr().add(at)));
                        }
                        _mm256_storeu_ps(output.as_mut_ptr().add(at), value);
                    }
                }
            }
        }
    }
}

/// The transpose of eight rows of eight values.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose(v: [__m256; LANE]) -> [__m256; LANE] {
    let mut pairs = [_mm256_setzero_ps(); LANE];
    for i in 0..LANE / 2 {
        pairs[2 * i] = _mm256_unpacklo_ps(v[2 * i], v[2 * i + 1]);
        pairs[2 * i + 1] = _mm256_unpackhi_ps(v[2 * i], v[2 * i + 1]);
    }
    let mut quads = [_mm256_setzero_ps(); LANE];
    for half in [0, 4] {
        quads[half] = _mm256_shuffle_ps::<0x44>(pairs[half], pairs[half + 2]);
        quads[half + 1] = _mm256_shuffle_ps::<0xEE>(pairs[half], pairs[half + 2]);
        quads[half + 2] = _mm256_shuffle_ps::<0x44>(pairs[half + 1], pairs[half + 3]);
        quads[half + 3] = _mm256_shuffle_ps::<0xEE>(pairs[half + 1], pairs[half + 3]);
    }
    let mut rows = [_mm256_setzero_ps(); LANE];
    for i in 0..LANE / 2 {
        rows[i] = _mm256_permute2f128_ps::<0x20>(quads[i], quads[i + 4]);
        rows[i + 4] = _mm256_permute2f128_ps::<0x31>(quads[i], quads[i + 4]);
    }
    rows
}

/// Even and odd values of `d[..16]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn split(d: *const f32) -> (__m256, __m256) {
    // SAFETY: the caller vouches for sixteen values.
    let (low, high) = unsafe { (_mm256_loadu_ps(d), _mm256_loadu_ps(d.add(LANE))) };
    let even = _mm256_shuffle_ps::<0x88>(low, high);
    let odd = _mm256_shuffle_ps::<0xDD>(low, high);
    let order = |v: __m256| _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(v)));
    (order(even), order(odd))
}

/// One channel's row of each `V_j` from its padded input, `2 * stride + 2` values.
#[target_feature(enable = "avx2,fma")]
unsafe fn pairs_of(padded: &[f32], stride: usize, to: [*mut f32; 4]) {
    assert!(padded.len() >= 2 * stride + 2 && stride.is_multiple_of(LANE));
    for t in (0..stride).step_by(LANE) {
        // SAFETY: the last load ends at `2 * stride + 2`; the caller vouches for `to`.
        unsafe {
            let (e0, o0) = split(padded.as_ptr().add(2 * t));
            let (e1, o1) = split(padded.as_ptr().add(2 * t + 2));
            _mm256_storeu_ps(to[0].add(t), _mm256_sub_ps(e0, e1));
            _mm256_storeu_ps(to[1].add(t), _mm256_add_ps(o0, e1));
            _mm256_storeu_ps(to[2].add(t), _mm256_sub_ps(e1, o0));
            _mm256_storeu_ps(to[3].add(t), _mm256_sub_ps(o0, o1));
        }
    }
}
