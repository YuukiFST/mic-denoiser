//! Softmax over rows and the gates of a GRU cell.

use tract_onnx::tract_core::internal::*;
use tract_onnx::tract_core::ops::gru_cell::GruEpilogue;
use tract_onnx::tract_core::ops::nn::{Softmax, SoftmaxKind};

use super::kernels::{self, LANE};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RowSoftmax {
    length: usize,
}

pub fn from_softmax(
    model: &TypedModel,
    node: &TypedNode,
    op: &Softmax,
) -> TractResult<Option<TypedModelPatch>> {
    let fact = model.outlet_fact(node.inputs[0])?;
    rule_if!(fact.datum_type == f32::datum_type() && op.kind == SoftmaxKind::Softmax);
    rule_if!(*op.axes == [fact.rank() - 1]);
    rule_if_some!(length = fact.shape[fact.rank() - 1].as_i64());
    let length = length as usize;
    rule_if!(length > 0 && length.is_multiple_of(LANE));
    TypedModelPatch::replace_single_op(model, node, &node.inputs, RowSoftmax { length }).map(Some)
}

impl Op for RowSoftmax {
    fn name(&self) -> StaticName {
        "RowSoftmax".into()
    }

    op_as_typed_op!();
}

impl TypedOp for RowSoftmax {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(inputs[0].without_value()))
    }

    as_op!();
}

impl EvalOp for RowSoftmax {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let mut tensor = args_1!(inputs).into_tensor();
        let mut view = tensor.try_as_plain_ram_mut()?;
        for row in view.as_slice_mut::<f32>()?.chunks_exact_mut(self.length) {
            // SAFETY: the op exists only on CPUs with AVX2 and FMA.
            unsafe { kernels::softmax(row) };
        }
        Ok(tvec!(tensor.into_tvalue()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GruGates {
    hidden: usize,
}

pub fn from_gru(
    model: &TypedModel,
    node: &TypedNode,
    op: &GruEpilogue,
) -> TractResult<Option<TypedModelPatch>> {
    let floats = model.outlet_fact(node.inputs[2])?.datum_type == f32::datum_type();
    rule_if!(floats && op.hidden > 0 && op.hidden.is_multiple_of(LANE));
    let gates = GruGates { hidden: op.hidden };
    TypedModelPatch::replace_single_op(model, node, &node.inputs, gates).map(Some)
}

impl Op for GruGates {
    fn name(&self) -> StaticName {
        "GruGates".into()
    }

    op_as_typed_op!();
}

impl TypedOp for GruGates {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(inputs[2].without_value()))
    }

    as_op!();
}

impl EvalOp for GruGates {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (from_input, from_hidden, hidden) = args_3!(inputs);
        let from_input = from_input.try_as_plain_ram()?.as_slice::<f32>()?;
        let from_hidden = from_hidden.try_as_plain_ram()?.as_slice::<f32>()?;
        // SAFETY: the loop below writes every row; the lengths are checked first.
        let mut next = unsafe { Tensor::uninitialized::<f32>(hidden.shape())? };
        let hidden = hidden.try_as_plain_ram()?.as_slice::<f32>()?;
        ensure!(from_input.len() == 3 * hidden.len() && from_hidden.len() == 3 * hidden.len());
        ensure!(hidden.len().is_multiple_of(self.hidden));
        let mut view = next.try_as_plain_ram_mut()?;
        let rows = view.as_slice_mut::<f32>()?.chunks_exact_mut(self.hidden);
        for (((next, hidden), from_input), from_hidden) in rows
            .zip(hidden.chunks_exact(self.hidden))
            .zip(from_input.chunks_exact(3 * self.hidden))
            .zip(from_hidden.chunks_exact(3 * self.hidden))
        {
            // SAFETY: the op exists only on CPUs with AVX2 and FMA.
            unsafe { kernels::gru_gates(from_input, from_hidden, hidden, next) };
        }
        Ok(tvec!(next.into_tvalue()))
    }
}
