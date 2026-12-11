"""Single-frame engines that plug into `dsp.stream_wave`."""

import copy
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from denoiser.dsp import SYMMETRIC_OVERLAP
from denoiser.model.network import Denoiser, SingleFrame


def exported_overlap(model: Path) -> int:
    """The window overlap the model was trained with, from the model.json next to it."""
    description = model.with_suffix(".json")
    if not description.exists():
        return SYMMETRIC_OVERLAP
    fields = json.loads(description.read_text(encoding="utf-8"))
    return fields.get("overlap", SYMMETRIC_OVERLAP)


def single_frame_model(model: Denoiser) -> SingleFrame:
    """Evaluation copy on the CPU with the batch norms fused, as exported."""
    return SingleFrame(copy.deepcopy(model).cpu().eval().fuse_norms()).eval()


class TorchStep:
    def __init__(self, model: Denoiser) -> None:
        self._frame = single_frame_model(model)
        self._state = model.initial_state(1).cpu()

    @torch.inference_mode()
    def __call__(self, spec: np.ndarray) -> np.ndarray:
        enhanced, self._state = self._frame(torch.from_numpy(spec)[None], self._state)
        return enhanced[0].numpy()


class OnnxStep:
    """Contract 2 model on one CPU thread."""

    def __init__(self, path: Path) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.state = np.zeros(self.session.get_inputs()[1].shape, np.float32)

    def __call__(self, spec: np.ndarray) -> np.ndarray:
        enhanced, self.state = self.session.run(None, {"spec": spec[None], "state": self.state})
        return enhanced[0]
