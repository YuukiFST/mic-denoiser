"""Contract 1 STFT: a batched differentiable torch version and a frame-by-frame numpy version."""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 48_000
FRAME = 960
HOP = 480
BINS = FRAME // 2 + 1
DELAY = FRAME - HOP

SpectrumStep = Callable[[np.ndarray], np.ndarray]


def sine_window() -> np.ndarray:
    return np.sin(np.pi * (np.arange(FRAME) + 0.5) / FRAME)


def _torch_window(like: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(sine_window()).to(like)


def stft(wave: torch.Tensor) -> torch.Tensor:
    """[B, T] -> [B, T // HOP, BINS, 2]; frame t ends at sample (t + 1) * HOP."""
    primed = F.pad(wave, (DELAY, 0))
    frames = primed.unfold(-1, FRAME, HOP) * _torch_window(wave)
    return torch.view_as_real(torch.fft.rfft(frames))


def istft(spec: torch.Tensor) -> torch.Tensor:
    """[B, frames, BINS, 2] -> [B, frames * HOP], delayed by DELAY samples like the stream."""
    frames = torch.fft.irfft(torch.view_as_complex(spec.contiguous()), n=FRAME)
    frames = frames * _torch_window(frames)
    previous_tail = F.pad(frames[:, :-1, HOP:], (0, 0, 1, 0))
    return (frames[..., :HOP] + previous_tail).flatten(1)


def stft_aligned(wave: torch.Tensor) -> torch.Tensor:
    """STFT with the extra frames that let `istft_aligned` return every input sample."""
    flush = DELAY + -wave.shape[-1] % HOP
    return stft(F.pad(wave, (0, flush)))


def istft_aligned(spec: torch.Tensor, length: int) -> torch.Tensor:
    """Inverse of `stft_aligned`: output sample n corresponds to input sample n."""
    return istft(spec)[:, DELAY : DELAY + length]


class StreamingStft:
    """Numpy reference of the real-time loop: one HOP of samples in, one HOP out."""

    def __init__(self) -> None:
        self._window = sine_window()
        self._input = np.zeros(FRAME)
        self._overlap = np.zeros(HOP)

    def analyse(self, hop: np.ndarray) -> np.ndarray:
        self._input = np.concatenate([self._input[HOP:], hop])
        spectrum = np.fft.rfft(self._input * self._window)
        return np.stack([spectrum.real, spectrum.imag], axis=-1).astype(np.float32)

    def synthesise(self, spec: np.ndarray) -> np.ndarray:
        frame = np.fft.irfft(spec[:, 0] + 1j * spec[:, 1], n=FRAME) * self._window
        out = self._overlap + frame[:HOP]
        self._overlap = frame[HOP:]
        return out.astype(np.float32)


def stream_wave(wave: np.ndarray, step: SpectrumStep) -> np.ndarray:
    """Run `step` ([BINS, 2] -> [BINS, 2]) over a mono wave; output is delayed by DELAY samples.

    A trailing partial hop is zero-padded and the result cut to the input length.
    """
    padded = np.pad(wave, (0, -len(wave) % HOP))
    transform = StreamingStft()
    hops = [
        transform.synthesise(step(transform.analyse(padded[i : i + HOP])))
        for i in range(0, len(padded), HOP)
    ]
    return np.concatenate(hops)[: len(wave)] if hops else np.zeros(0, np.float32)
