//! `output = left x right + bias + residual`, for matrix products and convolutions along one axis.
//!
//! The columns of the output are the axis that is contiguous in memory, so a tile multiplies one
//! value of `left` with eight neighbouring values of `right`. What differs between a matrix
//! product and a convolution is only where row `k` of `right` starts.

use std::cell::RefCell;
use std::sync::Arc;

use tract_onnx::tract_core::internal::*;

use super::kernels::{self, LANE, Tile};

thread_local! {
    /// Rearranged `right` operand of the op being evaluated; it grows on the first frame only.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Built only by `super::layout`, which checks that every index below stays inside its operand.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Linear {
    pub batch: usize,
    pub rows: usize,
    pub columns: usize,
    /// Length of the summed axis.
    pub inner: usize,
    pub tile_rows: usize,
    pub tile_lanes: usize,
    pub left: Left,
    pub right: Right,
    pub bias: Option<Bias>,
    /// The last input is added to the output.
    pub residual: bool,
    /// Distance in the output between two batches and between two rows.
    pub output_strides: [usize; 2],
    pub output_shape: TVec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Left {
    /// Panels of `tile_rows` rows, each stored column after column.
    Constant(Arc<Tensor>),
    Input {
        batch_stride: usize,
        row_stride: usize,
        inner_stride: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Right {
    /// Panels of `tile_lanes` lanes, and the rows of each panel outside which it is all zero.
    Constant {
        panels: Arc<Tensor>,
        used: Vec<(usize, usize)>,
        offsets: Vec<usize>,
    },
    /// Row `k` is contiguous in the input at `offsets[k]`.
    Rows {
        batch_stride: usize,
        offsets: Vec<usize>,
    },
    /// The input holds the transpose: one row per output column, `row_stride` apart.
    Transposed {
        batch_stride: usize,
        row_stride: usize,
        offsets: Vec<usize>,
    },
    Windows(Windows),
}

/// Rows of a convolution's `right`: the input shifted by each kernel position.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Windows {
    pub channels: usize,
    pub length: usize,
    /// 1 or 2.
    pub stride: usize,
    pub pad_before: usize,
    /// Scratch values per channel.
    pub span: usize,
    pub offsets: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Bias {
    PerRow(Arc<Tensor>),
    PerColumn(Arc<Tensor>),
}

impl Op for Linear {
    fn name(&self) -> StaticName {
        "Linear".into()
    }

    op_as_typed_op!();
}

impl TypedOp for Linear {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output_shape)))
    }

    as_op!();
}

impl EvalOp for Linear {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let mut inputs = inputs.iter();
        let mut next_input = || floats(inputs.next().context("missing input")?);
        let left = match &self.left {
            Left::Constant(panels) => floats(panels)?,
            Left::Input { .. } => next_input()?,
        };
        let right = match &self.right {
            Right::Constant { panels, .. } => floats(panels)?,
            _ => next_input()?,
        };
        let residual = if self.residual {
            Some(next_input()?)
        } else {
            None
        };

        // SAFETY: `start_output` writes every value before anything reads it.
        let mut output = unsafe { Tensor::uninitialized::<f32>(&self.output_shape)? };
        let mut view = output.try_as_plain_ram_mut()?;
        let values = view.as_slice_mut::<f32>()?;
        self.start_output(values, residual)?;
        SCRATCH.with_borrow_mut(|scratch| {
            for batch in 0..self.batch {
                self.add_product(left, right, batch, scratch, values);
            }
        });
        Ok(tvec!(output.into_tvalue()))
    }
}

pub fn floats(tensor: &Tensor) -> TractResult<&[f32]> {
    tensor.try_as_plain_ram()?.as_slice::<f32>()
}

impl Linear {
    /// Bias plus residual, the value the product is added to.
    fn start_output(&self, output: &mut [f32], residual: Option<&[f32]>) -> TractResult<()> {
        // `layout` attaches a bias only to one batch of contiguous rows.
        let rows = output.chunks_exact_mut(self.columns).enumerate();
        let residual_row = |row: usize| residual.map(|r| &r[row * self.columns..][..self.columns]);
        match &self.bias {
            None => match residual {
                Some(residual) => output.copy_from_slice(residual),
                None => output.fill(0.0),
            },
            Some(Bias::PerRow(bias)) => {
                for ((row, output), &bias) in rows.zip(floats(bias)?) {
                    match residual_row(row) {
                        // SAFETY: the op exists only on CPUs with AVX2 and FMA.
                        Some(residual) => unsafe { kernels::add_scalar(output, residual, bias) },
                        None => output.fill(bias),
                    }
                }
            }
            Some(Bias::PerColumn(bias)) => {
                let bias = floats(bias)?;
                for (row, output) in rows {
                    match residual_row(row) {
                        // SAFETY: as above.
                        Some(residual) => unsafe { kernels::add(output, residual, bias) },
                        None => output.copy_from_slice(bias),
                    }
                }
            }
        }
        Ok(())
    }

    fn add_product(
        &self,
        left: &[f32],
        right: &[f32],
        batch: usize,
        scratch: &mut Vec<f32>,
        output: &mut [f32],
    ) {
        let (right, offsets): (&[f32], &[usize]) = match &self.right {
            Right::Constant { offsets, .. } => (right, offsets),
            Right::Rows {
                batch_stride,
                offsets,
            } => (&right[batch * batch_stride..], offsets),
            Right::Transposed {
                batch_stride,
                row_stride,
                offsets,
            } => {
                let size = self.inner * self.columns;
                scratch.resize(scratch.len().max(size), 0.0);
                let from = &right[batch * batch_stride..];
                assert!(from.len() >= (self.columns - 1) * row_stride + self.inner);
                // SAFETY: both buffers hold every value, both sides are multiples of `LANE`, and
                // the op exists only on CPUs with AVX2 and FMA.
                unsafe {
                    kernels::transpose(
                        from.as_ptr(),
                        *row_stride,
                        self.columns,
                        self.inner,
                        scratch.as_mut_ptr(),
                    );
                }
                (scratch, offsets)
            }
            Right::Windows(windows) => {
                windows.fill(right, scratch);
                (scratch, &windows.offsets)
            }
        };
        let output = &mut output[batch * self.output_strides[0]..];
        let last_row = (self.rows - 1) * self.output_strides[1];
        assert!(output.len() >= last_row + self.columns && offsets.len() == self.inner);

        let rows = (0..self.rows).step_by(self.tile_rows);
        let columns = (0..self.columns).step_by(self.tile_lanes * LANE);
        // The outer loop walks the constant operand: each of its panels stays in the L1 cache
        // while the other operand passes by.
        if matches!(self.left, Left::Constant(_)) {
            for row in rows {
                for column in columns.clone() {
                    self.add_tile(left, right, offsets, [batch, row, column], output);
                }
            }
        } else {
            for column in columns {
                for row in rows.clone() {
                    self.add_tile(left, right, offsets, [batch, row, column], output);
                }
            }
        }
    }

    #[inline(always)]
    fn add_tile(
        &self,
        left: &[f32],
        right: &[f32],
        offsets: &[usize],
        [batch, row, column]: [usize; 3],
        output: &mut [f32],
    ) {
        let width = self.tile_lanes * LANE;
        let rows = self.tile_rows.min(self.rows - row);
        let columns = width.min(self.columns - column);
        let (a, a_row, a_step) = match self.left {
            Left::Constant(_) => (&left[row * self.inner..], 1, self.tile_rows),
            Left::Input {
                batch_stride,
                row_stride,
                inner_stride,
            } => {
                let start = batch * batch_stride + row * row_stride;
                (&left[start..], row_stride, inner_stride)
            }
        };
        let c_row = self.output_strides[1];
        let output = &mut output[row * c_row + column..];
        let mut tile = Tile {
            k: 0..self.inner,
            a: a.as_ptr(),
            a_row,
            a_step,
            b: right[column..].as_ptr(),
            offsets,
            c: output.as_mut_ptr(),
            c_row,
            accumulate: true,
        };
        // SAFETY: `layout` checks the shapes, so every index into `left` and `right` is inside,
        // and `add_product` has checked `output`. The op exists only on CPUs with AVX2 and FMA.
        unsafe {
            if let Right::Constant { used, .. } = &self.right {
                let (from, to) = used[column / width];
                tile.k = from..to;
                tile.b = right[column * self.inner..].as_ptr();
                if columns < width {
                    // The last panel is padded to full width, so its tile needs the room too.
                    let mut padded = [0.0; kernels::MAX_TILE];
                    tile.c = padded.as_mut_ptr();
                    tile.c_row = width;
                    kernels::run_tile(rows, self.tile_lanes, &tile);
                    for (r, padded) in padded.chunks_exact(width).take(rows).enumerate() {
                        let output = &mut output[r * c_row..][..columns];
                        for (to, from) in output.iter_mut().zip(padded) {
                            *to += from;
                        }
                    }
                    return;
                }
            } else if columns < width {
                for _ in 0..columns / LANE {
                    kernels::run_tile(rows, 1, &tile);
                    tile.b = tile.b.add(LANE);
                    tile.c = tile.c.add(LANE);
                }
                return;
            }
            kernels::run_tile(rows, self.tile_lanes, &tile);
        }
    }
}

impl Windows {
    /// Copies the input with its zero padding; a stride of two splits it into even and odd
    /// positions, so that the values one kernel position reads are neighbours.
    fn fill(&self, input: &[f32], scratch: &mut Vec<f32>) {
        scratch.resize(scratch.len().max(self.channels * self.span), 0.0);
        let channels = scratch.chunks_exact_mut(self.span);
        for (input, scratch) in input.chunks_exact(self.length).zip(channels) {
            if self.stride == 1 {
                pad(scratch, self.pad_before, self.length).copy_from_slice(input);
                continue;
            }
            let (even, odd) = scratch.split_at_mut(self.span / 2);
            let half = self.length / 2;
            let before = self.pad_before / 2;
            let (first, second) = if self.pad_before.is_multiple_of(2) {
                (pad(even, before, half), pad(odd, before, half))
            } else {
                (pad(odd, before, half), pad(even, before + 1, half))
            };
            // SAFETY: the op exists only on CPUs with AVX2 and FMA.
            unsafe { kernels::deinterleave(input, first, second) };
        }
    }
}

/// Zeroes `row` around the `length` values that start at `before`, and returns those.
fn pad(row: &mut [f32], before: usize, length: usize) -> &mut [f32] {
    let (head, rest) = row.split_at_mut(before);
    let (values, tail) = rest.split_at_mut(length);
    head.fill(0.0);
    tail.fill(0.0);
    values
}
