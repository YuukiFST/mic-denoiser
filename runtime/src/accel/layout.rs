//! Finds the nodes a `Linear` op can replace and describes how it reaches their operands.

use std::sync::Arc;

use tract_onnx::tract_core::internal::*;
use tract_onnx::tract_core::ops::binary::TypedBinOp;
use tract_onnx::tract_core::ops::cnn::{Conv, KernelFormat, PaddingSpec};
use tract_onnx::tract_core::ops::einsum::EinSum;
use tract_onnx::tract_core::ops::math::Add;
use tract_onnx::tract_core::ops::nn::DataFormat;

use super::float_shape;
use super::kernels::LANE;
use super::linear::{Bias, Left, Linear, Right, Windows, floats};
use super::winograd;

/// An axis longer than one, with its stride in each input and in the output.
#[derive(Clone, Copy)]
struct Axis {
    length: usize,
    strides: [usize; 2],
    output_stride: usize,
}

/// The axes of a matrix product by role; `free` ones belong to a single input.
struct Roles {
    batch: Vec<Axis>,
    inner: Vec<Axis>,
    free: [Vec<Axis>; 2],
}

const UNIT: Axis = Axis {
    length: 1,
    strides: [0; 2],
    output_stride: 0,
};

/// Replaces a matrix product, or returns `None` when its layout does not suit the tiles.
pub fn from_einsum(
    model: &TypedModel,
    node: &TypedNode,
    op: &EinSum,
) -> TractResult<Option<TypedModelPatch>> {
    let facts = model.node_input_facts(node.id)?;
    rule_if!(op.q_params.is_none() && facts.len() == 2);
    rule_if_some!(first = float_shape(facts[0]));
    rule_if_some!(second = float_shape(facts[1]));
    rule_if_some!(output_shape = float_shape(&node.outputs[0].fact));
    rule_if_some!(roles = roles(op, [&first, &second], &output_shape));
    let Roles {
        batch,
        mut inner,
        free,
    } = roles;
    rule_if!(batch.len() <= 1 && free.iter().all(|axes| axes.len() <= 1) && !inner.is_empty());
    let batch = batch.first().copied().unwrap_or(UNIT);
    let contiguous = |axes: &[Axis]| axes.first().is_some_and(|axis| axis.output_stride == 1);
    rule_if_some!(right = (0..2).find(|&side| contiguous(&free[side])));
    let left = 1 - right;
    let row = free[left].first().copied().unwrap_or(UNIT);
    let column = free[right][0];

    let constants = [&facts[0].konst, &facts[1].konst];
    rule_if!(constants.iter().all(|constant| constant.is_none()) || batch.length == 1);
    // Several summed axes act as one when they are neighbours in the operand that is an input.
    let input_side = if constants[left].is_some() {
        right
    } else {
        left
    };
    inner.sort_by_key(|axis| std::cmp::Reverse(axis.strides[input_side]));
    let left_offsets = offsets(&inner, left);
    let right_offsets = offsets(&inner, right);

    let sparse = match constants[right] {
        Some(matrix) => {
            let zeros = floats(matrix)?.iter().filter(|&&value| value == 0.0);
            zeros.count() * 2 > matrix.len()
        }
        None => false,
    };
    let (tile_rows, tile_lanes) = tile_shape(row.length, column.length, sparse);
    let left_operand = if let Some(matrix) = constants[left] {
        pack_left(
            floats(matrix)?,
            row.length,
            row.strides[left],
            &left_offsets,
            tile_rows,
        )?
    } else {
        rule_if_some!(inner_stride = even_step(&left_offsets));
        Left::Input {
            batch_stride: batch.strides[left],
            row_stride: row.strides[left],
            inner_stride,
        }
    };
    let right_operand = if let Some(matrix) = constants[right] {
        pack_right(
            floats(matrix)?,
            column.length,
            column.strides[right],
            &right_offsets,
            tile_lanes * LANE,
        )?
    } else if column.strides[right] == 1 {
        rule_if!(column.length.is_multiple_of(LANE));
        Right::Rows {
            batch_stride: batch.strides[right],
            offsets: right_offsets.clone(),
        }
    } else {
        let inner = right_offsets.len();
        rule_if!(column.length.is_multiple_of(LANE) && inner.is_multiple_of(LANE));
        rule_if!(even_step(&right_offsets) == Some(1));
        Right::Transposed {
            batch_stride: batch.strides[right],
            row_stride: column.strides[right],
            offsets: (0..inner).map(|k| k * column.length).collect(),
        }
    };
    let linear = Linear {
        batch: batch.length,
        rows: row.length,
        columns: column.length,
        inner: right_offsets.len(),
        tile_rows,
        tile_lanes,
        left: left_operand,
        right: right_operand,
        bias: None,
        residual: false,
        output_strides: [batch.output_stride, row.output_stride],
        output_shape,
    };
    let inputs = [left, right]
        .into_iter()
        .filter(|&side| constants[side].is_none())
        .map(|side| node.inputs[side])
        .collect();
    replace(model, node, linear, inputs, |linear| Ok(Box::new(linear))).map(Some)
}

/// Replaces a convolution along the last axis, or returns `None` for any other.
pub fn from_conv(
    model: &TypedModel,
    node: &TypedNode,
    op: &Conv,
) -> TractResult<Option<TypedModelPatch>> {
    let pool = &op.pool_spec;
    let channels_first = matches!(pool.data_format, DataFormat::NCHW | DataFormat::CHW);
    rule_if!(channels_first && op.kernel_fmt == KernelFormat::OIHW);
    rule_if!(op.group == 1 && op.q_params.is_none() && node.inputs.len() == 3);
    rule_if_some!(input = float_shape(model.outlet_fact(node.inputs[0])?));
    rule_if_some!(output_shape = float_shape(&node.outputs[0].fact));
    rule_if_some!(kernel = &model.outlet_fact(node.inputs[1])?.konst);
    rule_if_some!(bias = &model.outlet_fact(node.inputs[2])?.konst);
    rule_if!(kernel.datum_type() == f32::datum_type() && bias.datum_type() == f32::datum_type());
    let [outputs, channels, .., taps] = *kernel.shape() else {
        return Ok(None);
    };
    let length = input[input.len() - 1];
    let columns = output_shape[output_shape.len() - 1];
    let one_dimensional = input.iter().product::<usize>() == channels * length
        && output_shape.iter().product::<usize>() == outputs * columns
        && kernel.len() == outputs * channels * taps;
    rule_if!(one_dimensional && columns.is_multiple_of(LANE) && bias.len() == outputs);
    rule_if!(
        pool.dilations
            .iter()
            .flatten()
            .all(|&dilation| dilation == 1)
    );
    let stride = pool
        .strides
        .as_ref()
        .and_then(|strides| strides.last().copied())
        .unwrap_or(1);
    rule_if!(stride == 1 || (stride == 2 && length.is_multiple_of(2)));
    let PaddingSpec::Explicit(before, after) = &pool.padding else {
        return Ok(None);
    };
    rule_if_some!((&pad_before, other_before) = before.split_last());
    rule_if_some!((&pad_after, other_after) = after.split_last());
    rule_if!(other_before.iter().chain(other_after).all(|&pad| pad == 0));

    let padded = pad_before + length + pad_after;
    let half = padded.div_ceil(2) + 1;
    let span = if stride == 1 { padded } else { 2 * half };
    let offset = |channel: usize, tap: usize| match stride {
        1 => channel * span + tap,
        _ => channel * span + tap % 2 * half + tap / 2,
    };
    let windows = Windows {
        channels,
        length,
        stride,
        pad_before,
        span,
        offsets: (0..channels * taps)
            .map(|k| offset(k / taps, k % taps))
            .collect(),
    };
    let (tile_rows, tile_lanes) = tile_shape(outputs, columns, false);
    let inner: Vec<usize> = (0..channels * taps).collect();
    let linear = Linear {
        batch: 1,
        rows: outputs,
        columns,
        inner: inner.len(),
        tile_rows,
        tile_lanes,
        left: pack_left(floats(kernel)?, outputs, inner.len(), &inner, tile_rows)?,
        right: Right::Windows(windows),
        bias: Some(Bias::PerRow(bias.clone())),
        residual: false,
        output_strides: [0, columns],
        output_shape,
    };
    let inputs = tvec!(node.inputs[0]);
    if stride == 1 && taps == 3 {
        let kernel = floats(kernel)?;
        return replace(model, node, linear, inputs, |linear| {
            winograd::from_linear(linear, kernel)
        })
        .map(Some);
    }
    replace(model, node, linear, inputs, |linear| Ok(Box::new(linear))).map(Some)
}

/// Wires the op `finish` makes of `linear` in place of `node` and of the additions that follow it.
fn replace(
    model: &TypedModel,
    node: &TypedNode,
    mut linear: Linear,
    mut inputs: TVec<OutletId>,
    finish: impl FnOnce(Linear) -> TractResult<Box<dyn TypedOp>>,
) -> TractResult<TypedModelPatch> {
    let mut last = node;
    while let Some((next, other)) = following_addition(model, last)? {
        let fact = model.outlet_fact(other)?;
        if let Some(constant) = &fact.konst {
            let bias = bias_of(&linear, constant)?;
            if bias.is_none() {
                break;
            }
            linear.bias = bias;
        } else if !linear.residual && float_shape(fact).as_ref() == Some(&linear.output_shape) {
            inputs.push(other);
            linear.residual = true;
        } else {
            break;
        }
        last = next;
    }
    let mut patch = TypedModelPatch::default();
    let taps = patch.taps(model, &inputs)?;
    let outputs = patch.wire_node(&last.name, finish(linear)?, &taps)?;
    patch.shunt_outside(model, last.id.into(), outputs[0])?;
    Ok(patch)
}

/// The addition that is the only reader of `node`, and its other operand.
fn following_addition<'a>(
    model: &'a TypedModel,
    node: &TypedNode,
) -> TractResult<Option<(&'a TypedNode, OutletId)>> {
    rule_if!(!model.outputs.contains(&node.id.into()));
    let [reader] = &node.outputs[0].successors[..] else {
        return Ok(None);
    };
    let next = model.node(reader.node);
    let is_addition = next
        .op_as::<TypedBinOp>()
        .is_some_and(|op| op.0.is::<Add>());
    rule_if!(is_addition);
    Ok(Some((next, next.inputs[1 - reader.slot])))
}

fn bias_of(linear: &Linear, constant: &Arc<Tensor>) -> TractResult<Option<Bias>> {
    let contiguous = linear.rows == 1 || linear.output_strides[1] == linear.columns;
    rule_if!(linear.bias.is_none() && linear.batch == 1 && contiguous);
    let (shape, output) = (constant.shape(), &linear.output_shape);
    rule_if!(constant.datum_type() == f32::datum_type() && shape.len() == output.len());
    rule_if!((0..shape.len()).all(|axis| shape[axis] == 1 || shape[axis] == output[axis]));
    // With one batch, the output's axes longer than one are the rows, if any, and the columns.
    let column_axis = (0..shape.len()).rev().find(|&axis| output[axis] > 1);
    let per_column = column_axis.is_some_and(|axis| shape[axis] > 1);
    Ok(if constant.len() == 1 {
        let rows = vec![floats(constant)?[0]; linear.rows];
        Some(Bias::PerRow(tensor1(&rows).into_arc_tensor()))
    } else if per_column && constant.len() == linear.columns {
        Some(Bias::PerColumn(constant.clone()))
    } else if !per_column {
        Some(Bias::PerRow(constant.clone()))
    } else {
        None
    })
}

/// Sorts the axes by role, or returns `None` when one has no place in a matrix product.
fn roles(op: &EinSum, shapes: [&TVec<usize>; 2], output: &TVec<usize>) -> Option<Roles> {
    let input_strides = shapes.map(|shape| Tensor::natural_strides(shape));
    let output_strides = Tensor::natural_strides(output);
    let mut roles = Roles {
        batch: vec![],
        inner: vec![],
        free: [vec![], vec![]],
    };
    for mapping in op.axes.iter_all_axes() {
        let mut positions = [None; 2];
        for (position, axes) in positions.iter_mut().zip(&mapping.inputs) {
            if axes.len() > 1 {
                return None;
            }
            *position = axes.first().copied();
        }
        if mapping.outputs[0].len() > 1 {
            return None;
        }
        let in_output = mapping.outputs[0].first().copied();
        let lengths = [0, 1].map(|side| positions[side].map(|at: usize| shapes[side][at]));
        let output_length = in_output.map(|at| output[at]);
        let length = lengths.iter().flatten().copied().max().or(output_length)?;
        let same = |other: usize| other == length;
        if !(lengths.iter().flatten().copied().all(same) && output_length.is_none_or(same)) {
            return None;
        }
        if length == 1 {
            continue;
        }
        let stride_in = |side: usize| positions[side].map_or(0, |at| input_strides[side][at]);
        let axis = Axis {
            length,
            strides: [stride_in(0) as usize, stride_in(1) as usize],
            output_stride: in_output.map_or(0, |at| output_strides[at]) as usize,
        };
        match (positions, in_output) {
            ([Some(_), Some(_)], Some(_)) => roles.batch.push(axis),
            ([Some(_), Some(_)], None) => roles.inner.push(axis),
            ([Some(_), None], Some(_)) => roles.free[0].push(axis),
            ([None, Some(_)], Some(_)) => roles.free[1].push(axis),
            _ => return None,
        }
    }
    Some(roles)
}

/// Where each value of the summed axes lies in one operand, the first axis varying slowest.
fn offsets(inner: &[Axis], side: usize) -> Vec<usize> {
    inner.iter().fold(vec![0], |starts, axis| {
        let step = |start: &usize| {
            let start = *start;
            (0..axis.length).map(move |i| start + i * axis.strides[side])
        };
        starts.iter().flat_map(step).collect()
    })
}

fn even_step(offsets: &[usize]) -> Option<usize> {
    let step = offsets.get(1).copied().unwrap_or(1);
    let even = offsets.iter().enumerate().all(|(k, &at)| at == k * step);
    even.then_some(step)
}

/// Rows and lanes of the tiles. A sparse `right` gets narrow tiles, which skip more of its zeros.
fn tile_shape(rows: usize, columns: usize, sparse: bool) -> (usize, usize) {
    if rows == 1 && columns.is_multiple_of(12 * LANE) && !sparse {
        (1, 12)
    } else {
        (6, 2)
    }
}

fn pack_left(
    matrix: &[f32],
    rows: usize,
    row_stride: usize,
    inner: &[usize],
    tile_rows: usize,
) -> TractResult<Left> {
    let panels = pack(matrix, rows, row_stride, inner, tile_rows)?;
    Ok(Left::Constant(panels.into_arc_tensor()))
}

fn pack_right(
    matrix: &[f32],
    columns: usize,
    column_stride: usize,
    inner: &[usize],
    width: usize,
) -> TractResult<Right> {
    let panels = pack(matrix, columns, column_stride, inner, width)?;
    let in_use = |row: &[f32]| row.iter().any(|&value| value != 0.0);
    let used = floats(&panels)?
        .chunks_exact(width * inner.len())
        .map(|panel| {
            let mut rows = panel.chunks_exact(width);
            let from = rows.clone().position(in_use).unwrap_or(0);
            let to = rows.rposition(in_use).map_or(from, |last| last + 1);
            (from, to)
        })
        .collect();
    Ok(Right::Constant {
        panels: panels.into_arc_tensor(),
        used,
        offsets: (0..inner.len()).map(|k| k * width).collect(),
    })
}

/// Cuts a matrix into panels of `width` neighbours along its free axis, zeros filling the last.
pub(super) fn pack(
    matrix: &[f32],
    length: usize,
    stride: usize,
    inner: &[usize],
    width: usize,
) -> TractResult<Tensor> {
    let mut panels = Tensor::zero::<f32>(&[length.next_multiple_of(width), inner.len()])?;
    let mut view = panels.try_as_plain_ram_mut()?;
    let packed = view.as_slice_mut::<f32>()?;
    for i in 0..length {
        let panel = i / width * width * inner.len();
        for (k, offset) in inner.iter().enumerate() {
            packed[panel + k * width + i % width] = matrix[i * stride + offset];
        }
    }
    Ok(panels)
}
