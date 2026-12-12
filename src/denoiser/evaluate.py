"""Score a checkpoint on the validation split, or enhance one file through the streaming path.

uv run python -m denoiser.evaluate runs/base/best.pt [--output scores.json]
    [--validation-rooms room_20261210_211327.wav]
uv run python -m denoiser.evaluate runs/base/best.pt --wav in.wav out.wav
uv run python -m denoiser.evaluate artifacts/model.onnx --wav in.wav out.wav
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile
import soxr
import torch
from pystoi import stoi

from denoiser.data.streams import DATA_DIR, own_voice_streams
from denoiser.dsp import SAMPLE_RATE, stream_wave
from denoiser.model import Denoiser, enhance_wave
from denoiser.model.checkpoint import load_model
from denoiser.model.data_source import open_loader, resolve_source
from denoiser.model.metrics import (
    CLEAN_INPUT_SNR_DB,
    attenuation,
    decibels,
    impact_attenuation,
    is_speech,
    pause_attenuation,
    si_sdr,
    snr,
)
from denoiser.model.streaming import OnnxStep, TorchStep, exported_overlap

CLEAN_INPUT = "clean input"
SNR_BUCKETS = [
    ("below 0 dB", 0.0),
    ("0 to 10 dB", 10.0),
    ("10 to 20 dB", 20.0),
    ("20 to 30 dB", 30.0),
    ("above 30 dB", CLEAN_INPUT_SNR_DB),
    (CLEAN_INPUT, float("inf")),
]
IMPACT_BUCKETS = [
    ("impact louder than speech", 0.0),
    ("0 to 5 dB", 5.0),
    ("5 to 10 dB", 10.0),
    ("10 dB and more", float("inf")),
]


def read_mono(path: Path) -> np.ndarray:
    """First step of every file path: mono float32 at the model's sample rate."""
    samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    return mono if rate == SAMPLE_RATE else soxr.resample(mono, rate, SAMPLE_RATE)


def enhance_file(model_path: Path, source: Path, target: Path) -> None:
    """The streaming delay is removed, so the two files line up."""
    if model_path.suffix == ".onnx":
        step, overlap = OnnxStep(model_path), exported_overlap(model_path)
    else:
        model, _ = load_model(model_path)
        step, overlap = TorchStep(model), model.config.overlap
    noisy = read_mono(source)
    enhanced = stream_wave(np.pad(noisy, (0, overlap)), step, overlap)[overlap:]
    soundfile.write(target, enhanced, SAMPLE_RATE, subtype="FLOAT")


def _bucket(snr_db: float) -> str:
    return next(name for name, limit in SNR_BUCKETS if snr_db < limit)


def _summary(rows: list[dict]) -> dict[str, float]:
    means = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
    return {
        "segments": len(rows),
        **means,
        "si_sdr_improvement": means["si_sdr_enhanced"] - means["si_sdr_noisy"],
        "stoi_improvement": means["stoi_enhanced"] - means["stoi_noisy"],
    }


@torch.inference_mode()
def score(model: Denoiser, options: dict, source: str) -> dict:
    device = next(model.parameters()).device
    rows: dict[str, list[dict]] = defaultdict(list)
    quiet: list[float] = []
    for batch in open_loader(source, split="val", **options):
        noisy, clean = batch["noisy"].to(device), batch["clean"].to(device)
        enhanced = enhance_wave(model, noisy)
        speech = is_speech(clean)
        quiet += attenuation(noisy, enhanced)[~speech].tolist()
        noisy, clean, enhanced = noisy[speech], clean[speech], enhanced[speech]
        levels = snr(noisy, clean).tolist()
        sdr_before, sdr_after = si_sdr(noisy, clean).tolist(), si_sdr(enhanced, clean).tolist()
        noisy, clean, enhanced = (wave.cpu().numpy() for wave in (noisy, clean, enhanced))
        for i, level in enumerate(levels):
            rows[_bucket(level)].append(
                {
                    "si_sdr_noisy": sdr_before[i],
                    "si_sdr_enhanced": sdr_after[i],
                    "stoi_noisy": float(stoi(clean[i], noisy[i], SAMPLE_RATE)),
                    "stoi_enhanced": float(stoi(clean[i], enhanced[i], SAMPLE_RATE)),
                }
            )
    mixtures = [row for name, bucket in rows.items() if name != CLEAN_INPUT for row in bucket]
    return {
        "all_mixtures": _summary(mixtures),
        "by_snr": {name: _summary(rows[name]) for name, _ in SNR_BUCKETS if rows[name]},
        "noise_only": {
            "segments": len(quiet),
            "attenuation_db": float(np.mean(quiet)) if quiet else None,
        },
    }


@torch.inference_mode()
def score_impact(model: Denoiser, options: dict, split: str = "val_impact") -> dict:
    """An impacts-over-speech set, bucketed by speech peak over impact peak.

    `val_impact` is held-out public speech and impacts; `val_own` is the owner's voice and room.
    """
    device = next(model.parameters()).device
    rows: dict[str, list[dict]] = defaultdict(list)
    for batch in open_loader("real", split=split, **options):
        noisy, clean, impact = (batch[key].to(device) for key in ("noisy", "clean", "impact"))
        enhanced = enhance_wave(model, noisy)
        levels = decibels(clean.abs().amax(-1).square(), impact.abs().amax(-1).square()).tolist()
        sdr_before, sdr_after = si_sdr(noisy, clean).tolist(), si_sdr(enhanced, clean).tolist()
        reduced = impact_attenuation(clean, enhanced, impact).tolist()
        noisy, clean, enhanced = (wave.cpu().numpy() for wave in (noisy, clean, enhanced))
        for i, level in enumerate(levels):
            bucket = next(name for name, limit in IMPACT_BUCKETS if level < limit)
            rows[bucket].append(
                {
                    "si_sdr_noisy": sdr_before[i],
                    "si_sdr_enhanced": sdr_after[i],
                    "stoi_noisy": float(stoi(clean[i], noisy[i], SAMPLE_RATE)),
                    "stoi_enhanced": float(stoi(clean[i], enhanced[i], SAMPLE_RATE)),
                    "impact_attenuation_db": reduced[i],
                }
            )
    every = [row for bucket in rows.values() for row in bucket]
    return {
        "all": _impact_summary(every),
        "by_impact_level": {
            name: _impact_summary(rows[name]) for name, _ in IMPACT_BUCKETS if rows[name]
        },
    }


@torch.inference_mode()
def score_pause(model: Denoiser, options: dict) -> dict:
    """The `val_pause` set: how far impacts inside a pause of the speech are pushed down."""
    device = next(model.parameters()).device
    reduced, sdr = [], []
    for batch in open_loader("real", split="val_pause", **options):
        noisy, clean, impact = (batch[key].to(device) for key in ("noisy", "clean", "impact"))
        enhanced = enhance_wave(model, noisy)
        reduced += pause_attenuation(clean, noisy, enhanced, impact).tolist()
        sdr += si_sdr(enhanced, clean).tolist()
    measured = [value for value in reduced if not np.isnan(value)]
    return {
        "segments": len(reduced),
        "si_sdr_enhanced": float(np.mean(sdr)),
        "pause_attenuation_db": float(np.mean(measured)) if measured else None,
        "pause_attenuation_segments": len(measured),
    }


def _impact_summary(rows: list[dict]) -> dict[str, float]:
    """`_summary`, with the attenuation averaged over the rows that have impact frames."""
    measured = [row["impact_attenuation_db"] for row in rows]
    measured = [value for value in measured if not np.isnan(value)]
    plain = [{k: v for k, v in row.items() if k != "impact_attenuation_db"} for row in rows]
    return _summary(plain) | {
        "impact_attenuation_db": float(np.mean(measured)) if measured else None,
        "impact_attenuation_segments": len(measured),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path, help="checkpoint (.pt), or .onnx with --wav")
    parser.add_argument("--wav", nargs=2, type=Path, metavar=("IN", "OUT"))
    parser.add_argument("--output", type=Path, help="also write the JSON here")
    parser.add_argument("--source", choices=["auto", "real", "synthetic"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--segment-seconds", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--validation-rooms",
        nargs="+",
        metavar="FILE",
        help="room recordings the validation mixtures may use, to keep scores comparable",
    )
    arguments = parser.parse_args()
    if arguments.wav:
        enhance_file(arguments.model, *arguments.wav)
        return

    model, checkpoint = load_model(arguments.model, arguments.device)
    options = {
        "batch_size": arguments.batch_size,
        "segment_seconds": arguments.segment_seconds,
        "num_workers": arguments.workers,
        "seed": 0,
    }
    data = resolve_source(arguments.source)
    validation = (
        options | {"validation_rooms": arguments.validation_rooms} if data == "real" else options
    )
    report = {
        "checkpoint": str(arguments.model),
        "step": checkpoint["step"],
        "data": data,
        "validation_rooms": arguments.validation_rooms,
        **score(model, validation, arguments.source),
    }
    if data == "real":
        report["impact_over_speech"] = score_impact(model, options)
        report["impact_in_pause"] = score_pause(model, validation)
        if own_voice_streams("val", DATA_DIR):
            report["own_voice"] = score_impact(model, options, "val_own")
    text = json.dumps(report, indent=2)
    print(text)
    if arguments.output:
        arguments.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
