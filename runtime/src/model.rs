//! Streaming ONNX model of Contract 2 in `PLAN.md`.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use realfft::num_complex::Complex32;
use tract_onnx::prelude::*;

use crate::accel;
use crate::recycle;
use crate::stft::{BINS, HOP};

const SPEC_SHAPE: [usize; 3] = [1, BINS, 2];

pub struct Model {
    session: TypedSimpleState,
    state: TValue,
}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        let plan = tract_onnx::onnx()
            .model_for_path(path)
            .and_then(|model| model.into_typed())
            .and_then(|model| model.into_decluttered())
            .and_then(accel::accelerate)
            .and_then(|model| model.into_optimized())
            .and_then(|model| model.into_runnable())
            .with_context(|| format!("cannot load model {}", path.display()))?;
        let state_shape = check_signature(plan.model())
            .with_context(|| format!("{} does not follow Contract 2", path.display()))?;
        Ok(Self {
            session: plan.spawn()?,
            state: Tensor::zero::<f32>(&state_shape)?.into_tvalue(),
        })
    }

    /// Replaces the noisy `spectrum` with the enhanced one and advances the model state.
    pub fn enhance(&mut self, spectrum: &mut [Complex32]) -> Result<()> {
        recycle::reuse_blocks_on_this_thread();
        let mut spec = Tensor::zero::<f32>(&SPEC_SHAPE)?;
        let mut view = spec.try_as_plain_ram_mut()?;
        let (pairs, _) = view.as_slice_mut::<f32>()?.as_chunks_mut::<2>();
        for (pair, bin) in pairs.iter_mut().zip(spectrum.iter()) {
            *pair = [bin.re, bin.im];
        }
        let mut outputs = self
            .session
            .run(tvec!(spec.into_tvalue(), self.state.clone()))?;
        self.state = outputs.remove(1);
        let enhanced = outputs[0].try_as_plain_ram()?.as_slice::<f32>()?;
        for (bin, &[re, im]) in spectrum.iter_mut().zip(enhanced.as_chunks::<2>().0) {
            *bin = Complex32::new(re, im);
        }
        Ok(())
    }
}

/// The STFT window overlap the model was trained with, from the JSON file next to it.
///
/// Without that file or its `overlap` field it is `HOP`, the symmetric sine window.
pub fn stft_overlap(model: &Path) -> Result<usize> {
    let path = model.with_extension("json");
    if !path.exists() {
        return Ok(HOP);
    }
    let parse = || -> Result<usize> {
        let description: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let Some(field) = description.get("overlap") else {
            return Ok(HOP);
        };
        let overlap = field.as_u64().map(|overlap| overlap as usize);
        overlap
            .filter(|overlap| (1..=HOP).contains(overlap))
            .with_context(|| format!("overlap is {field}, expected an integer from 1 to {HOP}"))
    };
    parse().with_context(|| format!("cannot read model description {}", path.display()))
}

/// Returns the shape of `state`.
fn check_signature(model: &TypedModel) -> Result<Vec<usize>> {
    let static_shape = |fact: &TypedFact| -> Result<Vec<usize>> {
        ensure!(
            fact.datum_type == f32::datum_type(),
            "tensor is {:?}, expected float32",
            fact.datum_type
        );
        let shape = fact.shape.as_concrete();
        Ok(shape
            .with_context(|| format!("shape {:?} is not static", fact.shape))?
            .to_vec())
    };
    ensure!(
        model.inputs.len() == 2 && model.outputs.len() == 2,
        "expected inputs (spec, state) and outputs (enh, state_out)"
    );
    let spec = static_shape(model.input_fact(0)?)?;
    let state = static_shape(model.input_fact(1)?)?;
    let enh = static_shape(model.output_fact(0)?)?;
    let state_out = static_shape(model.output_fact(1)?)?;
    ensure!(
        spec == SPEC_SHAPE && enh == SPEC_SHAPE,
        "spec is {spec:?} and enh is {enh:?}, expected {SPEC_SHAPE:?}"
    );
    ensure!(
        state.len() == 2 && state[0] == 1 && state == state_out,
        "state is {state:?} and state_out is {state_out:?}, expected [1, S] for both"
    );
    Ok(state)
}
