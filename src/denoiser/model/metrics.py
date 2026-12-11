import torch
from torch import Tensor

SILENCE_RMS = 1e-4  # -80 dBFS: below this the target counts as noise only
CLEAN_INPUT_SNR_DB = 60.0  # above this the input has no noise to remove


def decibels(numerator: Tensor, denominator: Tensor) -> Tensor:
    return 10 * torch.log10((numerator + 1e-10) / (denominator + 1e-10))


def si_sdr(estimate: Tensor, target: Tensor) -> Tensor:
    """Scale-invariant SDR in dB per row of [B, T]."""
    estimate = estimate - estimate.mean(-1, keepdim=True)
    target = target - target.mean(-1, keepdim=True)
    gain = (estimate * target).sum(-1, keepdim=True) / (
        target.square().sum(-1, keepdim=True) + 1e-10
    )
    projection = gain * target
    return decibels(projection.square().sum(-1), (estimate - projection).square().sum(-1))


def snr(noisy: Tensor, clean: Tensor) -> Tensor:
    return decibels(clean.square().sum(-1), (noisy - clean).square().sum(-1))


def attenuation(noisy: Tensor, enhanced: Tensor) -> Tensor:
    """How far the output level sits below the input level, in dB."""
    return decibels(noisy.square().sum(-1), enhanced.square().sum(-1))


def is_speech(clean: Tensor) -> Tensor:
    return clean.square().mean(-1).sqrt() > SILENCE_RMS


def is_mixture(noisy: Tensor, clean: Tensor) -> Tensor:
    """Rows where an SI-SDR improvement means something: speech is present and so is noise."""
    return is_speech(clean) & (snr(noisy, clean) < CLEAN_INPUT_SNR_DB)
