"""Causal band-domain speech enhancer with one forward pass for both run modes.

`forward` takes any number of frames plus the state left by the previous call: a whole sequence
during training, a single frame in the real-time graph.

Sources of the design:
- time GRU + frequency attention blocks, no convolution along time, and batch norm fused into its
  neighbour at export: FastEnhancer, arXiv:2509.21867, sections 3 and 5.2.
- fine low bins with ERB bands above them: GTCRN, github.com/Xiaobin-Rong/gtcrn, class `ERB`.
- band gains plus a multi-frame complex filter for the low bins: DeepFilterNet, arXiv:2110.05588.
"""

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from denoiser.dsp import BINS, SYMMETRIC_OVERLAP, istft_aligned, stft_aligned
from denoiser.model.bands import analysis_matrix, band_centres, synthesis_matrix

POWER_FLOOR = 1e-8
FEATURES = 6


@dataclass(frozen=True)
class ModelConfig:
    bands: int = 96
    linear_bands: int = 40
    filter_bins: int = 160  # 8 kHz
    filter_order: int = 5
    channels: int = 64
    hidden: int = 64
    heads: int = 4
    blocks: int = 2
    level_decay: float = 0.99  # about 1 s at 100 frames per second
    overlap: int = SYMMETRIC_OVERLAP  # samples two output frames share; the algorithmic delay

    def to_dict(self) -> dict:
        return asdict(self)


class ConvNorm(nn.Sequential):
    """Convolution along frequency on [N, C, 1, F]."""

    def __init__(self, inputs: int, outputs: int, kernel: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(
                inputs, outputs, (1, kernel), (1, stride), (0, (kernel - 1) // 2), bias=False
            ),
            nn.BatchNorm2d(outputs),
        )


class LinearNorm(nn.Module):
    """Linear layer over channels with batch norm, on [N, F, C]."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.linear = nn.Linear(inputs, outputs, bias=False)
        self.norm: nn.Module = nn.BatchNorm1d(outputs)

    def forward(self, x: Tensor) -> Tensor:
        y = self.linear(x)
        if isinstance(self.norm, nn.Identity):
            return y
        return self.norm(y.flatten(0, 1)).view_as(y)

    def fuse(self) -> None:
        self.linear = nn.utils.fusion.fuse_linear_bn_eval(self.linear, self.norm)
        self.norm = nn.Identity()


class Upsample(nn.Module):
    """Doubles the frequency axis by moving channel pairs onto it (sub-pixel convolution)."""

    def __init__(self, inputs: int, outputs: int, kernel: int = 3) -> None:
        super().__init__()
        self.outputs = outputs
        self.conv = ConvNorm(inputs, 2 * outputs, kernel)

    def forward(self, x: Tensor) -> Tensor:
        n, _, _, f = x.shape
        y = self.conv(x).reshape(n, 2, self.outputs, f)
        return y.permute(0, 2, 3, 1).reshape(n, self.outputs, 1, 2 * f)


class FrequencyAttention(nn.Module):
    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.width = channels // heads
        self.qkv = nn.Linear(channels, 3 * channels, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        n, f, c = x.shape
        qkv = self.qkv(x).reshape(n, f, 3, self.heads, self.width).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        weights = torch.softmax((q * self.width**-0.5) @ k.transpose(2, 3), dim=-1)
        return (weights @ v).transpose(1, 2).reshape(n, f, c)


class TimeFrequencyBlock(nn.Module):
    """A GRU along time shared by all positions, then attention across positions."""

    def __init__(self, channels: int, hidden: int, heads: int) -> None:
        super().__init__()
        self.gru = nn.GRU(channels, hidden)
        self.gru_out = LinearNorm(hidden, channels)
        self.attention = FrequencyAttention(channels, heads)
        self.attention_out = LinearNorm(channels, channels)

    def forward(self, x: Tensor, hidden: Tensor, batch: int, frames: int) -> tuple[Tensor, Tensor]:
        """x: [B * T, F, C], hidden: [1, B * F, H]."""
        _, f, c = x.shape
        if batch == frames == 1:  # the layouts coincide, which saves the copies in real time
            y, hidden = self.gru(x, hidden)
        else:
            series = x.reshape(batch, frames, f, c).transpose(0, 1).reshape(frames, batch * f, c)
            y, hidden = self.gru(series, hidden)
            y = y.reshape(frames, batch, f, -1).transpose(0, 1).reshape(batch * frames, f, -1)
        x = x + self.gru_out(y)
        return x + self.attention_out(self.attention(x)), hidden


class Denoiser(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = cfg = config or ModelConfig()
        if cfg.bands % 4 or cfg.channels % cfg.heads:
            raise ValueError("bands must be divisible by 4 and channels by heads")
        self.positions = cfg.bands // 4
        self.history = cfg.filter_order - 1
        if self.history < 2:
            raise ValueError("filter_order must be at least 3: the features look two frames back")

        centres = band_centres(cfg.bands, cfg.linear_bands)
        synthesis = synthesis_matrix(centres)
        analysis = analysis_matrix(synthesis)
        self.filter_bands = int((centres < cfg.filter_bins).sum())
        low = analysis[: cfg.filter_bins].copy()
        low[:, self.filter_bands :] = 0
        low[:, : self.filter_bands] /= low[:, : self.filter_bands].sum(axis=0)
        identity_taps = np.zeros((2, cfg.filter_order, 1), np.float32)
        identity_taps[0, -1] = 1
        buffers = {
            "to_bands": analysis,
            "to_bins": synthesis,
            "low_to_bands": low,
            "to_low_bins": synthesis[:, : cfg.filter_bins],
            "identity_taps": identity_taps,
        }
        for name, matrix in buffers.items():
            self.register_buffer(name, torch.tensor(matrix), persistent=False)

        c = cfg.channels
        fine = c // 2
        self.encoder_in = ConvNorm(FEATURES, fine, 5)
        self.encoder_half = ConvNorm(fine, c, 5, stride=2)
        self.encoder_quarter = ConvNorm(c, c, 3, stride=2)
        self.position = nn.Parameter(torch.zeros(1, self.positions, c))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            TimeFrequencyBlock(c, cfg.hidden, cfg.heads) for _ in range(cfg.blocks)
        )
        self.up_half = Upsample(c, c)
        self.up_full = Upsample(c, fine)
        self.refine = ConvNorm(fine, fine, 3)
        self.head = nn.Conv2d(fine, 1 + 2 * cfg.filter_order, (1, 1))
        # Start as a pass-through: gains near one and an all-zero residual filter.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.constant_(self.head.bias[:1], 1.0)

        self.state_sizes = [
            2 * self.history * cfg.filter_bins,
            cfg.bands,
            1,
            *[self.positions * cfg.hidden] * cfg.blocks,
        ]

    @property
    def state_size(self) -> int:
        return sum(self.state_sizes)

    def initial_state(self, batch: int) -> Tensor:
        return self.position.new_zeros(batch, self.state_size)

    def fuse_norms(self) -> "Denoiser":
        """Fold every batch norm into the layer before it; call on an eval-mode copy."""
        for module in self.modules():
            if isinstance(module, LinearNorm):
                module.fuse()
            elif isinstance(module, ConvNorm):
                module[0] = nn.utils.fusion.fuse_conv_bn_eval(module[0], module[1])
                module[1] = nn.Identity()
        return self

    def _running_level(
        self, level: Tensor, mean: Tensor, weight: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Bias-corrected exponential mean of [B, T, bands] over time, from the stored state."""
        decay = self.config.level_decay
        frames = level.shape[1]
        if frames == 1:
            mean = decay * mean + (1 - decay) * level
            weight = decay * weight + (1 - decay)
            return mean / weight, mean, weight
        steps = torch.arange(frames, device=level.device)
        age = steps[:, None] - steps[None, :]
        kernel = torch.where(age >= 0, (1 - decay) * decay ** age.clamp_min(0), 0.0)
        carried = (decay ** (steps + 1))[None, :, None]
        means = kernel @ level + carried * mean
        weights = kernel.sum(dim=1)[None, :, None] + carried * weight
        return means / weights, means[:, -1:], weights[:, -1:]

    def _lagged(self, low: Tensor, frames: int) -> Tensor:
        """[B, 2, history + T, F] -> [B, 2, T, order, F], each frame with its past, oldest first."""
        if frames == 1:
            return low.unsqueeze(2)
        return low.unfold(2, self.config.filter_order, 1).transpose(3, 4)

    def _features(
        self, spec: Tensor, lagged: Tensor, mean: Tensor, weight: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """[B * T, FEATURES, 1, bands]: level, level over its running mean, and the complex
        coherence with the two previous frames, which carries harmonic frequency and tonality."""
        batch, _, frames, _ = spec.shape
        level = torch.log10((spec * spec).sum(1) @ self.to_bands + POWER_FLOOR) * 0.5
        average, mean, weight = self._running_level(level, mean, weight)
        levels = torch.stack([0.5 * (level + 1.5), level - average], dim=2)

        recent = lagged[:, :, :, -3:]
        real, imag = recent.unbind(1)
        now_real, now_imag = real[:, :, 2:], imag[:, :, 2:]
        past_real, past_imag = real[:, :, :2], imag[:, :, :2]
        products = torch.cat(
            [
                now_real * past_real + now_imag * past_imag,
                now_imag * past_real - now_real * past_imag,
            ],
            dim=2,
        )
        energy = (recent * recent).sum(1) @ self.low_to_bands
        norm = torch.sqrt(energy[:, :, 2:] * energy[:, :, :2] + POWER_FLOOR**2)
        coherence = (products @ self.low_to_bands) / torch.cat([norm, norm], dim=2)
        features = torch.cat([levels, coherence], dim=2)
        return features.reshape(batch * frames, FEATURES, 1, self.config.bands), mean, weight

    def _apply_filter(self, spec: Tensor, lagged: Tensor, gain: Tensor, taps: Tensor) -> Tensor:
        """gain: [B, T, bands], taps: [B, T, 2, order, bands] as a residual on the identity."""
        taps = taps @ self.to_low_bins + self.identity_taps
        tap_real, tap_imag = taps.unbind(2)
        real, imag = lagged.unbind(1)
        filtered = torch.stack(
            [
                (real * tap_real - imag * tap_imag).sum(2),
                (real * tap_imag + imag * tap_real).sum(2),
            ],
            dim=1,
        )
        full = torch.cat([filtered, spec[..., self.config.filter_bins :]], dim=3)
        return full * (gain @ self.to_bins).unsqueeze(1)

    def _network(
        self, x: Tensor, hidden: list[Tensor], batch: int, frames: int
    ) -> tuple[Tensor, list[Tensor]]:
        """Head output [B * T, 1 + 2 * order, 1, bands] and the next hidden states."""
        full = F.silu(self.encoder_in(x))
        half = F.silu(self.encoder_half(full))
        quarter = F.silu(self.encoder_quarter(half))
        y = quarter.squeeze(2).transpose(1, 2) + self.position
        new_hidden = []
        for block, h in zip(self.blocks, hidden, strict=True):
            y, h = block(y, h, batch, frames)
            new_hidden.append(h)
        y = y.transpose(1, 2).unsqueeze(2)
        y = F.silu(self.up_half(y))
        y = F.silu(self.up_full(y + half))
        y = F.silu(self.refine(y + full))
        return self.head(y), new_hidden

    def forward(self, spec: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """spec: [B, T, BINS, 2], state: [B, S] -> enhanced spectrum and the next state."""
        cfg = self.config
        batch, frames = spec.shape[:2]
        if state is None:
            state = self.initial_state(batch)
        past, mean, weight, *hidden = state.split(self.state_sizes, dim=1)

        with torch.autocast(spec.device.type, enabled=False):
            planar = spec.permute(0, 3, 1, 2)
            past = past.reshape(batch, 2, self.history, cfg.filter_bins)
            low = torch.cat([past, planar[..., : cfg.filter_bins]], dim=2)
            lagged = self._lagged(low, frames)
            features, mean, weight = self._features(
                planar, lagged, mean.unsqueeze(1), weight.unsqueeze(1)
            )
        hidden = [h.reshape(1, batch * self.positions, cfg.hidden) for h in hidden]
        outputs, hidden = self._network(features, hidden, batch, frames)
        with torch.autocast(spec.device.type, enabled=False):
            outputs = outputs.float().reshape(batch, frames, -1, cfg.bands)
            gain = torch.sigmoid(outputs[:, :, 0])
            taps = torch.tanh(outputs[:, :, 1:])
            taps = taps.reshape(batch, frames, 2, cfg.filter_order, cfg.bands)
            enhanced = self._apply_filter(planar, lagged, gain, taps).permute(0, 2, 3, 1)
        new_state = [low[:, :, frames:], mean, weight, *hidden]
        return enhanced, torch.cat([s.reshape(batch, -1).float() for s in new_state], dim=1)


class SingleFrame(nn.Module):
    """Contract 2 signature around `Denoiser`: spec [1, BINS, 2], state [1, S]."""

    def __init__(self, model: Denoiser) -> None:
        super().__init__()
        self.model = model

    def forward(self, spec: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        enhanced, state = self.model(spec.reshape(1, 1, BINS, 2), state)
        return enhanced.reshape(1, BINS, 2), state


def enhance_wave(model: Denoiser, noisy: Tensor) -> Tensor:
    """Sequence mode on waves [B, T]; the output is time-aligned with the input."""
    overlap = model.config.overlap
    enhanced, _ = model(stft_aligned(noisy, overlap))
    return istft_aligned(enhanced, noisy.shape[-1], overlap)
