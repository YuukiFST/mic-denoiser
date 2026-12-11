//! Faster replacements for the tract operators that dominate the model's run time.
//!
//! tract 0.23 copies operands into panels on every frame, gathers convolution inputs value by
//! value and stores matrix products one value at a time. The ops here compute the same functions
//! on the tensors where they lie. Operators they do not cover stay with tract, so every model of
//! Contract 2 still runs, and so does a CPU without AVX2.

mod activations;
mod elementwise;
mod kernels;
mod layout;
mod linear;
mod winograd;

use tract_onnx::tract_core::internal::*;
use tract_onnx::tract_core::ops::array::{Slice, TypedConcat};
use tract_onnx::tract_core::ops::binary::TypedBinOp;
use tract_onnx::tract_core::ops::cnn::Conv;
use tract_onnx::tract_core::ops::einsum::EinSum;
use tract_onnx::tract_core::ops::gru_cell::GruEpilogue;
use tract_onnx::tract_core::ops::nn::{Reduce, Softmax};

/// Rewrites a decluttered model; call it before `optimize`.
pub fn accelerate(mut model: TypedModel) -> TractResult<TypedModel> {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return Ok(model);
    }
    for id in model.eval_order()? {
        let node = model.node(id);
        let patch = if let Some(op) = node.op_as::<EinSum>() {
            layout::from_einsum(&model, node, op)?
        } else if let Some(op) = node.op_as::<Conv>() {
            layout::from_conv(&model, node, op)?
        } else if let Some(op) = node.op_as::<Softmax>() {
            activations::from_softmax(&model, node, op)?
        } else if let Some(op) = node.op_as::<GruEpilogue>() {
            activations::from_gru(&model, node, op)?
        } else if let Some(op) = node.op_as::<AxisOp>() {
            elementwise::from_move(&model, node, op)?
        } else if let Some(op) = node.op_as::<Reduce>() {
            elementwise::from_reduce(&model, node, op)?
        } else if let Some(op) = node.op_as::<TypedBinOp>() {
            match elementwise::from_binary(&model, node, op)? {
                Some(patch) => Some(patch),
                None => elementwise::from_product(&model, node, op)?,
            }
        } else if let Some(op) = node.op_as::<Slice>() {
            elementwise::from_slice(&model, node, op)?
        } else if let Some(op) = node.op_as::<TypedConcat>() {
            elementwise::from_concat(&model, node, op)?
        } else {
            None
        };
        if let Some(patch) = patch {
            patch.apply(&mut model)?;
        }
    }
    model.into_compact()
}

/// The shape of a plain `f32` tensor of fixed size, the only kind the ops here take.
fn float_shape(fact: &TypedFact) -> Option<TVec<usize>> {
    if fact.datum_type != f32::datum_type() || fact.exotic_fact.is_some() {
        return None;
    }
    fact.shape.as_concrete().map(|shape| shape.into())
}
