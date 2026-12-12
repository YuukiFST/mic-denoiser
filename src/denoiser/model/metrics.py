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


IMPACT_FRAME = 480  # 10 ms at 48 kHz
IMPACT_SPEECH_RANGE_DB = 30.0  # speech frames: within this of the loudest frame
IMPACT_AUDIBLE_DB = -10.0  # impact frames: impact at most this far below the speech in the frame


def _frame_power(wave: Tensor) -> Tensor:
    usable = wave.shape[-1] // IMPACT_FRAME * IMPACT_FRAME
    return wave[..., :usable].reshape(*wave.shape[:-1], -1, IMPACT_FRAME).square().sum(-1)


def impact_attenuation(clean: Tensor, enhanced: Tensor, impact: Tensor) -> Tensor:
    """dB from the impact energy to the output error energy, over speech frames holding an impact.

    The error also holds any speech damage in those frames, so this is a lower bound on how far
    the impacts were pushed down. NaN for rows without such frames.
    """
    speech, hits = _frame_power(clean), _frame_power(impact)
    active = speech >= speech.amax(-1, keepdim=True) * 10 ** (-IMPACT_SPEECH_RANGE_DB / 10)
    frames = active & (speech > 0) & (hits >= speech * 10 ** (IMPACT_AUDIBLE_DB / 10))
    error = _frame_power(enhanced - clean)
    attenuation_db = decibels((hits * frames).sum(-1), (error * frames).sum(-1))
    return attenuation_db.where(frames.any(-1), torch.nan)


def pause_attenuation(clean: Tensor, noisy: Tensor, enhanced: Tensor, impact: Tensor) -> Tensor:
    """dB from the input energy to the output energy, over silent-speech frames holding an impact.

    NaN for rows without such frames.
    """
    speech, hits = _frame_power(clean), _frame_power(impact)
    frames = (speech == 0) & (hits > 0)
    attenuation_db = decibels(
        (_frame_power(noisy) * frames).sum(-1), (_frame_power(enhanced) * frames).sum(-1)
    )
    return attenuation_db.where(frames.any(-1), torch.nan)
