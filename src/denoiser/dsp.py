"""Contract 1 STFT: a batched differentiable torch version and a frame-by-frame numpy version."""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 48_000
FRAME = 960
HOP = 480
BINS = FRAME // 2 + 1
SYMMETRIC_OVERLAP = HOP  # the plain sine window, and what a model without an `overlap` field uses

SpectrumStep = Callable[[np.ndarray], np.ndarray]


def analysis_window(overlap: int) -> np.ndarray:
    """Sine rise over FRAME - overlap samples, cosine fall over the last `overlap`."""
    if not 1 <= overlap <= HOP:
        raise ValueError(f"overlap must be from 1 to {HOP} samples, got {overlap}")
    rise, fall = np.arange(FRAME - overlap) + 0.5, np.arange(overlap) + 0.5
    return np.concatenate(
        [np.sin(np.pi / 2 * rise / len(rise)), np.cos(np.pi / 2 * fall / overlap)]
    )


def synthesis_window(overlap: int) -> np.ndarray:
    """Window over the last HOP + overlap samples of a frame; the rest of the frame is unused.

    Times the analysis window it is flat with squared-sine edges, so copies one HOP apart sum to 1.
    """
    edge = np.sin(np.pi / 2 * (np.arange(overlap) + 0.5) / overlap) ** 2
    product = np.concatenate([edge, np.ones(HOP - overlap), edge[::-1]])
    return product / analysis_window(overlap)[-len(product) :]


def stft(wave: torch.Tensor, overlap: int) -> torch.Tensor:
    """[B, T] -> [B, T // HOP, BINS, 2]; frame t ends at sample (t + 1) * HOP."""
    primed = F.pad(wave, (FRAME - HOP, 0))
    frames = primed.unfold(-1, FRAME, HOP) * torch.from_numpy(analysis_window(overlap)).to(wave)
    return torch.view_as_real(torch.fft.rfft(frames))


def istft(spec: torch.Tensor, overlap: int) -> torch.Tensor:
    """[B, frames, BINS, 2] -> [B, frames * HOP], delayed by `overlap` samples like the stream."""
    frames = torch.fft.irfft(torch.view_as_complex(spec.contiguous()), n=FRAME)
    frames = frames[..., -(HOP + overlap) :]
    frames = frames * torch.from_numpy(synthesis_window(overlap)).to(frames)
    previous_tail = F.pad(frames[:, :-1, HOP:], (0, HOP - overlap, 1, 0))
    return (frames[..., :HOP] + previous_tail).flatten(1)


def stft_aligned(wave: torch.Tensor, overlap: int) -> torch.Tensor:
    """STFT with the extra frames that let `istft_aligned` return every input sample."""
    flush = overlap + -(wave.shape[-1] + overlap) % HOP
    return stft(F.pad(wave, (0, flush)), overlap)


def istft_aligned(spec: torch.Tensor, length: int, overlap: int) -> torch.Tensor:
    """Inverse of `stft_aligned`: output sample n corresponds to input sample n."""
    return istft(spec, overlap)[:, overlap : overlap + length]


class StreamingStft:
    """Numpy reference of the real-time loop: one HOP of samples in, one HOP out."""

    def __init__(self, overlap: int) -> None:
        self._analysis = analysis_window(overlap)
        self._synthesis = synthesis_window(overlap)
        self._input = np.zeros(FRAME)
        self._tail = np.zeros(overlap)

    def analyse(self, hop: np.ndarray) -> np.ndarray:
        self._input = np.concatenate([self._input[HOP:], hop])
        spectrum = np.fft.rfft(self._input * self._analysis)
        return np.stack([spectrum.real, spectrum.imag], axis=-1).astype(np.float32)

    def synthesise(self, spec: np.ndarray) -> np.ndarray:
        frame = np.fft.irfft(spec[:, 0] + 1j * spec[:, 1], n=FRAME)
        frame = frame[-len(self._synthesis) :] * self._synthesis
        out = frame[:HOP]
        out[: len(self._tail)] += self._tail
        self._tail = frame[HOP:]
        return out.astype(np.float32)


def stream_wave(wave: np.ndarray, step: SpectrumStep, overlap: int) -> np.ndarray:
    """Run `step` ([BINS, 2] -> [BINS, 2]) over a mono wave; output is delayed by `overlap` samples.

    A trailing partial hop is zero-padded and the result cut to the input length.
    """
    padded = np.pad(wave, (0, -len(wave) % HOP))
    transform = StreamingStft(overlap)
    hops = [
        transform.synthesise(step(transform.analyse(padded[i : i + HOP])))
        for i in range(0, len(padded), HOP)
    ]
    return np.concatenate(hops)[: len(wave)] if hops else np.zeros(0, np.float32)
