//! AVX2 and FMA loops behind the ops of this module.
//!
//! Every function is `unsafe` because the caller promises that the CPU has AVX2 and FMA, which
//! `super::accelerate` checks before it creates any op.

use std::arch::x86_64::*;
use std::ops::Range;

pub const LANE: usize = 8;
/// Values in the largest tile.
pub const MAX_TILE: usize = 12 * LANE;

/// A product tile: `c[r][..] += sum over k of a[r * a_row + k * a_step] * b[offsets[k]..]`, or
/// `=` when `accumulate` is false.
pub struct Tile<'a> {
    pub k: Range<usize>,
    pub a: *const f32,
    pub a_row: usize,
    pub a_step: usize,
    pub b: *const f32,
    pub offsets: &'a [usize],
    pub c: *mut f32,
    pub c_row: usize,
    pub accumulate: bool,
}

/// `ROWS` rows of `LANES * LANE` columns.
#[target_feature(enable = "avx2,fma")]
unsafe fn tile<const ROWS: usize, const LANES: usize>(t: &Tile) {
    unsafe {
        let mut sums = [[_mm256_setzero_ps(); LANES]; ROWS];
        let offsets = t.offsets.as_ptr();
        for k in t.k.clone() {
            let b = t.b.add(*offsets.add(k));
            let a = t.a.add(k * t.a_step);
            let mut columns = [_mm256_setzero_ps(); LANES];
            for (lane, column) in columns.iter_mut().enumerate() {
                *column = _mm256_loadu_ps(b.add(lane * LANE));
            }
            for (row, sums) in sums.iter_mut().enumerate() {
                let factor = _mm256_broadcast_ss(&*a.add(row * t.a_row));
                for (sum, column) in sums.iter_mut().zip(&columns) {
                    *sum = _mm256_fmadd_ps(factor, *column, *sum);
                }
            }
        }
        for (row, sums) in sums.iter().enumerate() {
            for (lane, sum) in sums.iter().enumerate() {
                let c = t.c.add(row * t.c_row + lane * LANE);
                let value = if t.accumulate {
                    _mm256_add_ps(_mm256_loadu_ps(c), *sum)
                } else {
                    *sum
                };
                _mm256_storeu_ps(c, value);
            }
        }
    }
}

/// The tile shapes that fit the 16 vector registers.
pub unsafe fn run_tile(rows: usize, lanes: usize, t: &Tile) {
    unsafe {
        match (rows, lanes) {
            (1, 12) => tile::<1, 12>(t),
            (1, 2) => tile::<1, 2>(t),
            (2, 2) => tile::<2, 2>(t),
            (3, 2) => tile::<3, 2>(t),
            (4, 2) => tile::<4, 2>(t),
            (5, 2) => tile::<5, 2>(t),
            (6, 2) => tile::<6, 2>(t),
            (1, 1) => tile::<1, 1>(t),
            (2, 1) => tile::<2, 1>(t),
            (3, 1) => tile::<3, 1>(t),
            (4, 1) => tile::<4, 1>(t),
            (5, 1) => tile::<5, 1>(t),
            (6, 1) => tile::<6, 1>(t),
            _ => unreachable!("no {rows} x {lanes} tile"),
        }
    }
}

/// Writes the transpose of `rows` rows of `columns` values, both multiples of `LANE`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn transpose(
    from: *const f32,
    from_row: usize,
    rows: usize,
    columns: usize,
    to: *mut f32,
) {
    unsafe {
        for row in (0..rows).step_by(LANE) {
            for column in (0..columns).step_by(LANE) {
                let block = from.add(row * from_row + column);
                let mut v = [_mm256_setzero_ps(); LANE];
                for (i, v) in v.iter_mut().enumerate() {
                    *v = _mm256_loadu_ps(block.add(i * from_row));
                }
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
                for i in 0..LANE / 2 {
                    let low = _mm256_permute2f128_ps::<0x20>(quads[i], quads[i + 4]);
                    let high = _mm256_permute2f128_ps::<0x31>(quads[i], quads[i + 4]);
                    _mm256_storeu_ps(to.add((column + i) * rows + row), low);
                    _mm256_storeu_ps(to.add((column + i + 4) * rows + row), high);
                }
            }
        }
    }
}

/// Splits `from` into its even and odd positions.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn deinterleave(from: &[f32], even: &mut [f32], odd: &mut [f32]) {
    let (pairs, _) = from.as_chunks::<2>();
    for ((pair, even), odd) in pairs.iter().zip(even).zip(odd) {
        *even = pair[0];
        *odd = pair[1];
    }
}

/// The inverse of `deinterleave`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn interleave(even: &[f32], odd: &[f32], to: &mut [f32]) {
    let (pairs, _) = to.as_chunks_mut::<2>();
    for ((pair, even), odd) in pairs.iter_mut().zip(even).zip(odd) {
        *pair = [*even, *odd];
    }
}

/// `to[i] = from[2 * i] + from[2 * i + 1]`
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sum_pairs(from: &[f32], to: &mut [f32]) {
    let (pairs, _) = from.as_chunks::<2>();
    for (to, pair) in to.iter_mut().zip(pairs) {
        *to = pair[0] + pair[1];
    }
}

/// `to[i] += from[i]`
#[target_feature(enable = "avx2,fma")]
pub unsafe fn accumulate(to: &mut [f32], from: &[f32]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to += from;
    }
}

/// `to[i] = offset + from[i]`
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add_scalar(to: &mut [f32], from: &[f32], offset: f32) {
    for (to, from) in to.iter_mut().zip(from) {
        *to = from + offset;
    }
}

/// `to[i] = from[i] * factor`
#[target_feature(enable = "avx2,fma")]
pub unsafe fn scale(to: &mut [f32], from: &[f32], factor: f32) {
    for (to, from) in to.iter_mut().zip(from) {
        *to = from * factor;
    }
}

/// `to[i] = a[i] * b[i]`
#[target_feature(enable = "avx2,fma")]
pub unsafe fn multiply(to: &mut [f32], a: &[f32], b: &[f32]) {
    for ((to, a), b) in to.iter_mut().zip(a).zip(b) {
        *to = a * b;
    }
}

/// `to[i] = a[i] + b[i]`
#[target_feature(enable = "avx2,fma")]
pub unsafe fn add(to: &mut [f32], a: &[f32], b: &[f32]) {
    for ((to, a), b) in to.iter_mut().zip(a).zip(b) {
        *to = a + b;
    }
}

/// Cody-Waite reduction and the degree-5 fit that tract's own softmax uses.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp(x: __m256) -> __m256 {
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-87.0)),
        _mm256_set1_ps(88.0),
    );
    let power = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    let whole = _mm256_cvtepi32_ps(power);
    let rest = _mm256_fnmadd_ps(whole, _mm256_set1_ps(0.693_145_75), x);
    let rest = _mm256_fnmadd_ps(whole, _mm256_set1_ps(1.428_606_8e-6), rest);
    let mut fit = _mm256_set1_ps(8.297_654e-3);
    for coefficient in [
        4.191_538e-2,
        1.666_757_5e-1,
        4.999_889_4e-1,
        9.999_997e-1,
        1.000_000_1,
    ] {
        fit = _mm256_fmadd_ps(fit, rest, _mm256_set1_ps(coefficient));
    }
    let exponent = _mm256_slli_epi32::<23>(_mm256_add_epi32(power, _mm256_set1_epi32(127)));
    _mm256_mul_ps(fit, _mm256_castsi256_ps(exponent))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn horizontal_max(v: __m256) -> f32 {
    let half = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let pair = _mm_max_ps(half, _mm_movehl_ps(half, half));
    _mm_cvtss_f32(_mm_max_ps(pair, _mm_shuffle_ps::<1>(pair, pair)))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn horizontal_sum(v: __m256) -> f32 {
    let half = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
    _mm_cvtss_f32(_mm_add_ps(pair, _mm_shuffle_ps::<1>(pair, pair)))
}

/// Softmax of one row in place; its length is a multiple of `LANE`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn softmax(row: &mut [f32]) {
    unsafe {
        let (lanes, _) = row.as_chunks_mut::<LANE>();
        let mut max = _mm256_set1_ps(f32::NEG_INFINITY);
        for lane in lanes.iter() {
            max = _mm256_max_ps(max, _mm256_loadu_ps(lane.as_ptr()));
        }
        let max = _mm256_set1_ps(horizontal_max(max));
        let mut sum = _mm256_setzero_ps();
        for lane in lanes.iter_mut() {
            let weight = exp(_mm256_sub_ps(_mm256_loadu_ps(lane.as_ptr()), max));
            _mm256_storeu_ps(lane.as_mut_ptr(), weight);
            sum = _mm256_add_ps(sum, weight);
        }
        let scale = _mm256_set1_ps(horizontal_sum(sum).recip());
        for lane in lanes {
            let weight = _mm256_loadu_ps(lane.as_ptr());
            _mm256_storeu_ps(lane.as_mut_ptr(), _mm256_mul_ps(weight, scale));
        }
    }
}

/// `1 / (1 + exp(-x))`
#[inline]
#[target_feature(enable = "avx2,fma")]
fn sigmoid(x: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let decay = exp(_mm256_sub_ps(_mm256_setzero_ps(), x));
    _mm256_div_ps(one, _mm256_add_ps(one, decay))
}

/// One row of a GRU cell from its pre-activations, gates in the order update, reset, candidate.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gru_gates(from_input: &[f32], from_hidden: &[f32], hidden: &[f32], next: &mut [f32]) {
    let width = next.len();
    assert!(width.is_multiple_of(LANE) && hidden.len() == width);
    assert!(from_input.len() == 3 * width && from_hidden.len() == 3 * width);
    for i in (0..width).step_by(LANE) {
        // SAFETY: `i + LANE <= width`, and the lengths are checked above.
        unsafe {
            let load = |from: &[f32], at: usize| _mm256_loadu_ps(from.as_ptr().add(at));
            let sum = |at: usize| _mm256_add_ps(load(from_input, at), load(from_hidden, at));
            let update = sigmoid(sum(i));
            let reset = sigmoid(sum(width + i));
            let at = 2 * width + i;
            let preactivation = _mm256_fmadd_ps(reset, load(from_hidden, at), load(from_input, at));
            // tanh(x) = 2 sigmoid(2x) - 1
            let squashed = sigmoid(_mm256_add_ps(preactivation, preactivation));
            let candidate = _mm256_fmsub_ps(_mm256_set1_ps(2.0), squashed, _mm256_set1_ps(1.0));
            let change = _mm256_sub_ps(load(hidden, i), candidate);
            let mixed = _mm256_fmadd_ps(update, change, candidate);
            _mm256_storeu_ps(next.as_mut_ptr().add(i), mixed);
        }
    }
}
