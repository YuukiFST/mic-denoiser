"""Stand-in for `denoiser.data` (Contract 4): harmonic glides as speech plus coloured noise."""

from collections.abc import Iterator

import numpy as np
import soxr
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from denoiser.dsp import SAMPLE_RATE

VAL_SEGMENTS = 64
SNR_DB = (-5.0, 20.0)
SILENT_TARGET_PROBABILITY = 0.1


def _smooth_curve(
    rng: np.random.Generator, samples: int, rate_hz: float, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Random curve in [0, 1] with about `rate_hz` independent points per second."""
    points = max(4, int(samples / sample_rate * rate_hz) + 2)
    return np.interp(np.linspace(0, points - 1, samples), np.arange(points), rng.random(points))


def _voice(rng: np.random.Generator, samples: int) -> np.ndarray:
    """Formant-shaped harmonics, synthesised at a third of the rate because they end at 5 kHz."""
    rate = SAMPLE_RATE // 3
    short = -(-samples // 3)
    pitch = rng.uniform(80, 240) * 2 ** (0.6 * _smooth_curve(rng, short, 3, rate) - 0.3)
    phase = 2 * np.pi * np.cumsum(pitch) / rate
    knots = np.arange(0, short + 160, 160)
    slow_pitch = np.interp(knots, np.arange(short), pitch)
    formants = [
        rng.uniform(300, 800) * (1 + 0.5 * _smooth_curve(rng, len(knots), 4, 100)),
        rng.uniform(900, 2200) * (1 + 0.5 * _smooth_curve(rng, len(knots), 4, 100)),
        rng.uniform(2500, 4000) * np.ones(len(knots)),
    ]
    voice = np.zeros(short)
    for harmonic in range(1, 21):
        frequency = harmonic * slow_pitch
        envelope = sum(np.exp(-(((frequency - f) / (0.15 * f + 80)) ** 2)) for f in formants)
        amplitude = np.interp(np.arange(short), knots, (envelope + 0.02) / harmonic**0.5)
        voice += amplitude * np.sin(harmonic * phase)
    syllables = np.clip(3 * _smooth_curve(rng, short, 8, rate) - 1, 0, 1)
    return soxr.resample(voice * syllables, rate, SAMPLE_RATE)[:samples]


def _noise(rng: np.random.Generator, samples: int) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(samples))
    hz = np.fft.rfftfreq(samples, 1 / SAMPLE_RATE)
    spectrum *= np.maximum(hz, 50) ** -rng.uniform(0, 1.0)
    noise = np.fft.irfft(spectrum, samples)
    noise /= noise.std()
    t = np.arange(samples) / SAMPLE_RATE
    for harmonic in range(1, 4):
        hum = np.sin(2 * np.pi * 60 * harmonic * t + rng.uniform(0, 2 * np.pi))
        noise += rng.uniform(0, 0.5) * hum
    return noise * (0.7 + 0.6 * _smooth_curve(rng, samples, 1))


def synthetic_segment(rng: np.random.Generator, samples: int) -> tuple[np.ndarray, np.ndarray]:
    noise = _noise(rng, samples)
    level = 10 ** (rng.uniform(-40, -20) / 20)
    if rng.random() < SILENT_TARGET_PROBABILITY:
        clean = np.zeros(samples)
        noise *= level / noise.std()
    else:
        clean = _voice(rng, samples)
        clean *= level / (clean.std() + 1e-9)
        noise *= level / noise.std() * 10 ** (-rng.uniform(*SNR_DB) / 20)
    noisy = clean + noise
    scale = min(1.0, 0.99 / np.abs(noisy).max())
    return (noisy * scale).astype(np.float32), (clean * scale).astype(np.float32)


class _SyntheticSegments(IterableDataset):
    def __init__(self, split: str, samples: int, seed: int) -> None:
        self.split = split
        self.samples = samples
        self.seed = seed

    def _indices(self) -> Iterator[int]:
        worker = get_worker_info()
        index, step = (worker.id, worker.num_workers) if worker else (0, 1)
        while self.split == "train" or index < VAL_SEGMENTS:
            yield index
            index += step

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        stream = 0 if self.split == "train" else 1
        for index in self._indices():
            rng = np.random.default_rng([self.seed, stream, index])
            noisy, clean = synthetic_segment(rng, self.samples)
            yield {"noisy": torch.from_numpy(noisy), "clean": torch.from_numpy(clean)}


def build_dataloader(
    split: str,
    batch_size: int = 32,
    segment_seconds: float = 3.0,
    num_workers: int = 6,
    seed: int = 0,
) -> DataLoader:
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    samples = round(segment_seconds * SAMPLE_RATE)
    return DataLoader(
        _SyntheticSegments(split, samples, seed if split == "train" else 0),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
