"""Export a checkpoint for the runtime: uv run python -m denoiser.export runs/base/best.pt

Writes model.onnx and model.json (Contract 2) and the golden vectors (Contract 3), and fails when
the streaming, sequence and ONNX versions of the model disagree.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile
import torch

from denoiser.dsp import BINS, HOP, SAMPLE_RATE, StreamingStft, istft, stft, stream_wave
from denoiser.evaluate import read_mono
from denoiser.model import Denoiser
from denoiser.model.checkpoint import load_model
from denoiser.model.data_source import open_loader, resolve_source
from denoiser.model.streaming import OnnxStep, TorchStep, single_frame_model

OPSET = 17
TOLERANCE = 1e-4
VECTOR_SECONDS = 10
TIMED_FRAMES = 5000
WARMUP_FRAMES = 500


def _expect_close(name: str, actual: np.ndarray, expected: np.ndarray) -> float:
    error = float(np.abs(actual - expected).max())
    if not error <= TOLERANCE:
        raise AssertionError(f"{name}: maximum absolute difference {error:.3g} > {TOLERANCE}")
    return error


def write_onnx(model: Denoiser, path: Path) -> None:
    """Trace the single-frame graph, then let onnxruntime fold its constants offline."""
    traced = path.with_suffix(".traced.onnx")
    example = (torch.randn(1, BINS, 2), torch.zeros(1, model.state_size))
    with warnings.catch_warnings():
        # The TorchScript exporter warns about its own deprecation and about traced static shapes.
        warnings.simplefilter("ignore")
        torch.onnx.export(
            single_frame_model(model),
            example,
            str(traced),
            dynamo=False,
            opset_version=OPSET,
            input_names=["spec", "state"],
            output_names=["enh", "state_out"],
        )
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(path)
    ort.InferenceSession(str(traced), options, providers=["CPUExecutionProvider"])
    traced.unlink()

    graph = onnx.load(path)
    foreign = {node.op_type for node in graph.graph.node if node.domain not in ("", "ai.onnx")}
    if foreign:
        raise AssertionError(f"non-standard operators in the exported graph: {foreign}")
    del graph.opset_import[:]
    graph.opset_import.append(onnx.helper.make_opsetid("", OPSET))
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, path)


def check_stft(noisy: np.ndarray, overlap: int) -> dict[str, float]:
    """Contract 1: identity delayed by `overlap` samples, and the torch and numpy versions agree."""
    spectrum = stft(torch.from_numpy(noisy)[None], overlap)
    transform = StreamingStft(overlap)
    hops = noisy[: len(noisy) // HOP * HOP].reshape(-1, HOP)
    numpy_spectrum = np.stack([transform.analyse(hop) for hop in hops])
    streamed = stream_wave(noisy, lambda frame: frame, overlap)
    batched = istft(spectrum, overlap)[0].numpy()
    return {
        "numpy_identity": _expect_close("numpy STFT", streamed[overlap:], noisy[:-overlap]),
        "torch_identity": _expect_close("torch STFT", batched[overlap:], noisy[:-overlap]),
        "torch_vs_numpy_spectrum": _expect_close("spectra", spectrum[0].numpy(), numpy_spectrum),
        "torch_vs_numpy_wave": _expect_close("waves", batched, streamed),
    }


def check_equivalence(model: Denoiser, path: Path, noisy: np.ndarray) -> dict[str, float]:
    """Sequence mode, torch frame by frame and ONNX frame by frame.

    Random input is compared as spectra. The vector is compared as audio: the spectrum of loud
    speech is unnormalised, so float32 rounding alone comes close to an absolute tolerance.
    """
    overlap = model.config.overlap
    random = np.random.default_rng(0).normal(0, 0.1, SAMPLE_RATE * 3).astype(np.float32)
    errors = {}
    for name, wave in (("random", random), ("vector", noisy)):
        spectrum = stft(torch.from_numpy(wave)[None], overlap)
        with torch.inference_mode():
            sequence = model.cpu().eval()(spectrum)[0][0].numpy()
        frames = spectrum[0].numpy()
        torch_step, onnx_step = TorchStep(model), OnnxStep(path)
        torch_frames = np.stack([torch_step(frame) for frame in frames])
        onnx_frames = np.stack([onnx_step(frame) for frame in frames])
        if name == "vector":
            sequence, torch_frames, onnx_frames = (
                istft(torch.from_numpy(spectra)[None], overlap)[0].numpy()
                for spectra in (sequence, torch_frames, onnx_frames)
            )
        errors[f"{name}_sequence_vs_frames"] = _expect_close(name, torch_frames, sequence)
        errors[f"{name}_onnx_vs_torch"] = _expect_close(name, onnx_frames, torch_frames)
    return errors


def time_per_frame(path: Path, noisy: np.ndarray, overlap: int) -> dict[str, float]:
    frames = stft(torch.from_numpy(noisy)[None], overlap)[0].numpy()
    step = OnnxStep(path)
    durations = []
    for i in range(WARMUP_FRAMES + TIMED_FRAMES):
        frame = frames[i % len(frames)]
        started = time.perf_counter()
        step(frame)
        durations.append(time.perf_counter() - started)
    warm = np.array(durations[WARMUP_FRAMES:]) * 1e3
    return {
        "median_ms": round(float(np.median(warm)), 4),
        "p10_ms": round(float(np.percentile(warm, 10)), 4),
        "p99_ms": round(float(np.percentile(warm, 99)), 4),
    }


def vector_input(source: str) -> np.ndarray:
    """The first validation segments, joined to VECTOR_SECONDS."""
    loader = open_loader(source, split="val", batch_size=4, segment_seconds=3.0, num_workers=0)
    segments = next(iter(loader))["noisy"].numpy()
    return segments.reshape(-1)[: VECTOR_SECONDS * SAMPLE_RATE]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--source", choices=["auto", "real", "synthetic"], default="auto")
    arguments = parser.parse_args()

    vectors = arguments.output / "testvec"
    vectors.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_model(arguments.checkpoint)
    path = arguments.output / "model.onnx"
    write_onnx(model, path)

    # An existing input is kept: the validation set grows with new room recordings, and the
    # committed vector must not change with them.
    if not (vectors / "noisy.wav").exists():
        soundfile.write(
            vectors / "noisy.wav", vector_input(arguments.source), SAMPLE_RATE, subtype="FLOAT"
        )
    noisy = read_mono(vectors / "noisy.wav")
    overlap = model.config.overlap
    errors = check_stft(noisy, overlap) | check_equivalence(model, path, noisy)
    enhanced = stream_wave(noisy, OnnxStep(path), overlap)
    soundfile.write(vectors / "enhanced_ref.wav", enhanced, SAMPLE_RATE, subtype="FLOAT")

    report = {
        "sample_rate": SAMPLE_RATE,
        "hop": HOP,
        "overlap": overlap,
        "output_delay_samples": overlap,
        "state_size": model.state_size,
        "parameters": sum(p.numel() for p in model.parameters()),
        "opset": OPSET,
        "model_config": model.config.to_dict(),
        "checkpoint": arguments.checkpoint.as_posix(),
        "checkpoint_step": checkpoint["step"],
        "vector_source": resolve_source(arguments.source),
        "max_abs_errors": errors,
        "onnxruntime_single_thread": time_per_frame(path, noisy, overlap),
    }
    text = json.dumps(report, indent=2)
    (arguments.output / "model.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
