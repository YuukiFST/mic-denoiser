"""Level measurement and the random microphone colour applied to speech and public noise."""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from denoiser.data.streams import SAMPLE_RATE

LEVEL_FRAME = SAMPLE_RATE // 50
ACTIVE_RANGE_DB = 35.0
TILT_POINTS_HZ = np.geomspace(60, 20_000, 8)
# Zero-phase filtering wraps around the FFT block; the padding keeps the tail off the start.
EQ_PADDING = SAMPLE_RATE // 20


def active_rms(samples: np.ndarray) -> float:
    """RMS over the 20 ms frames within 35 dB of the loudest one, so pauses do not count."""
    usable = len(samples) // LEVEL_FRAME * LEVEL_FRAME
    if usable == 0:
        return 0.0
    frames = samples[:usable].reshape(-1, LEVEL_FRAME)
    power = np.einsum("ij,ij->i", frames, frames) / LEVEL_FRAME
    active = power >= power.max() * 10 ** (-ACTIVE_RANGE_DB / 10)
    return float(np.sqrt(power[active].mean()))


def random_colour(
    samples: np.ndarray, rng: np.random.Generator, band_limit_chance: float
) -> np.ndarray:
    """Gentle random EQ, sometimes a low cut and a band limit; zero phase, so no delay."""
    gains_db = np.clip(rng.normal(0, 2.5, len(TILT_POINTS_HZ)), -6, 6)
    low_cut_hz = rng.uniform(40, 160) if rng.random() < 0.5 else None
    band_limit_hz = rng.uniform(6_000, 18_000) if rng.random() < band_limit_chance else None

    size = next_fast_len(len(samples) + EQ_PADDING, real=True)
    spectrum = rfft(samples, size)
    frequency = np.maximum(np.arange(len(spectrum)) * (SAMPLE_RATE / size), 1.0)
    gain = 10 ** (np.interp(np.log(frequency), np.log(TILT_POINTS_HZ), gains_db) / 20)
    if low_cut_hz is not None:
        gain /= np.sqrt(1 + (low_cut_hz / frequency) ** 4)
    if band_limit_hz is not None:
        gain /= np.sqrt(1 + (frequency / band_limit_hz) ** 16)
    return irfft(spectrum * gain.astype(np.float32), size)[: len(samples)]
