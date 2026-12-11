//! Additions, sums along one axis and the two layouts of a spectrum: planes and pairs.

use tract_onnx::tract_core::internal::*;
use tract_onnx::tract_core::ops::binary::TypedBinOp;
use tract_onnx::tract_core::ops::math::Add;
use tract_onnx::tract_core::ops::nn::{Reduce, Reducer};

use super::linear::floats;
use super::{float_shape, kernels};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Elementwise {
    kind: Kind,
    output_shape: TVec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Kind {
    /// `a0 a1 .. b0 b1 ..` to `a0 b0 a1 b1 ..`
    PlanesToPairs,
    PairsToPlanes,
    /// Sums `length` rows of `width` values into one, for each block of `length` rows.
    SumRows {
        length: usize,
        width: usize,
    },
    AddSameShape,
}

pub fn from_move(
    model: &TypedModel,
    node: &TypedNode,
    op: &AxisOp,
) -> TractResult<Option<TypedModelPatch>> {
    let AxisOp::Move(from, to) = *op else {
        return Ok(None);
    };
    rule_if_some!(shape = float_shape(model.outlet_fact(node.inputs[0])?));
    let crossed = |axes: &[usize]| axes.iter().product::<usize>();
    let alone = |outside: &[usize]| crossed(outside) == 1;
    let kind = if from < to {
        rule_if!(shape[from] == 2 && alone(&shape[..from]) && alone(&shape[to + 1..]));
        Kind::PlanesToPairs
    } else {
        rule_if!(shape[from] == 2 && alone(&shape[..to]) && alone(&shape[from + 1..]));
        Kind::PairsToPlanes
    };
    replace(model, node, kind)
}

pub fn from_reduce(
    model: &TypedModel,
    node: &TypedNode,
    op: &Reduce,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(op.reducer == Reducer::Sum);
    let [axis] = op.axes[..] else {
        return Ok(None);
    };
    rule_if_some!(shape = float_shape(model.outlet_fact(node.inputs[0])?));
    let (length, width) = (shape[axis], shape[axis + 1..].iter().product());
    rule_if!(length > 0 && width > 0);
    replace(model, node, Kind::SumRows { length, width })
}

pub fn from_binary(
    model: &TypedModel,
    node: &TypedNode,
    op: &TypedBinOp,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(op.0.is::<Add>() && op.1.is_none());
    rule_if_some!(first = float_shape(model.outlet_fact(node.inputs[0])?));
    rule_if_some!(second = float_shape(model.outlet_fact(node.inputs[1])?));
    rule_if!(first == second);
    replace(model, node, Kind::AddSameShape)
}

fn replace(
    model: &TypedModel,
    node: &TypedNode,
    kind: Kind,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!(output_shape = float_shape(&node.outputs[0].fact));
    let op = Elementwise { kind, output_shape };
    TypedModelPatch::replace_single_op(model, node, &node.inputs, op).map(Some)
}

impl Op for Elementwise {
    fn name(&self) -> StaticName {
        format!("{:?}", self.kind).into()
    }

    op_as_typed_op!();
}

impl TypedOp for Elementwise {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::fact(&self.output_shape)))
    }

    as_op!();
}

impl EvalOp for Elementwise {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        // SAFETY: each branch below writes every value; the shapes were checked when it was made.
        let mut output = unsafe { Tensor::uninitialized::<f32>(&self.output_shape)? };
        let mut view = output.try_as_plain_ram_mut()?;
        let to = view.as_slice_mut::<f32>()?;
        let from = floats(&inputs[0])?;
        // SAFETY: the op exists only on CPUs with AVX2 and FMA.
        unsafe {
            match self.kind {
                Kind::PlanesToPairs => {
                    let (first, second) = from.split_at(from.len() / 2);
                    kernels::interleave(first, second, to);
                }
                Kind::PairsToPlanes => {
                    let (first, second) = to.split_at_mut(from.len() / 2);
                    kernels::deinterleave(from, first, second);
                }
                Kind::SumRows {
                    length: 2,
                    width: 1,
                } => kernels::sum_pairs(from, to),
                Kind::SumRows { length, width } => {
                    let blocks = from.chunks_exact(length * width);
                    for (block, to) in blocks.zip(to.chunks_exact_mut(width)) {
                        let (first, rest) = block.split_at(width);
                        to.copy_from_slice(first);
                        for row in rest.chunks_exact(width) {
                            kernels::accumulate(to, row);
                        }
                    }
                }
                Kind::AddSameShape => kernels::add(to, from, floats(&inputs[1])?),
            }
        }
        Ok(tvec!(output.into_tvalue()))
    }
}
