"""Perceptual band layout: single FFT bins at the bottom, ERB-spaced triangles above."""

import numpy as np

from denoiser.dsp import BINS, FRAME, SAMPLE_RATE


def _hz_to_erb(hz: np.ndarray) -> np.ndarray:
    return 21.4 * np.log10(0.00437 * hz + 1)


def _erb_to_hz(erb: np.ndarray) -> np.ndarray:
    return (10 ** (erb / 21.4) - 1) / 0.00437


def band_centres(bands: int, linear_bands: int) -> np.ndarray:
    """Strictly increasing bin index of each band centre, from bin 0 to the Nyquist bin."""
    bin_hz = SAMPLE_RATE / FRAME
    edges = _hz_to_erb(np.array([linear_bands * bin_hz, (BINS - 1) * bin_hz]))
    upper = _erb_to_hz(np.linspace(edges[0], edges[1], bands - linear_bands)) / bin_hz
    centres = np.concatenate([np.arange(linear_bands), np.round(upper)]).astype(int)
    for i in range(1, bands):
        centres[i] = max(centres[i], centres[i - 1] + 1)
    if centres[-1] != BINS - 1:
        raise ValueError(f"{bands} bands with {linear_bands} linear ones do not fit {BINS} bins")
    return centres


def synthesis_matrix(centres: np.ndarray) -> np.ndarray:
    """[bands, BINS] linear interpolation from band values to bins; each bin sums to 1."""
    bins = np.arange(BINS)
    identity = np.eye(len(centres))
    return np.stack([np.interp(bins, centres, row) for row in identity]).astype(np.float32)


def analysis_matrix(synthesis: np.ndarray) -> np.ndarray:
    """[BINS, bands] weights averaging the bins of each band; each band sums to 1."""
    return (synthesis / synthesis.sum(axis=1, keepdims=True)).T
