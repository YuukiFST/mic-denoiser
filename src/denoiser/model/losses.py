import torch
from torch import Tensor, nn

from denoiser.dsp import FRAME, HOP, SYMMETRIC_OVERLAP, analysis_window

RELATIVE_POWER_FLOOR = 1e-8  # keeps the compressed gradient finite when the target is silent
SCALE_FLOOR = 1e-4
SNR_LIMIT_DB = 40.0  # the top of the SNR range of the training mixtures


def _compress(spec: Tensor, exponent: float) -> tuple[Tensor, Tensor]:
    """Power-law compressed magnitude and the same magnitude carrying the phase."""
    power = spec.real.square() + spec.imag.square() + RELATIVE_POWER_FLOOR
    rescale = power ** ((exponent - 1) / 2)
    return power ** (exponent / 2), torch.view_as_real(spec) * rescale.unsqueeze(-1)


class DenoisingLoss(nn.Module):
    # Compressed magnitude + complex MSE, exponent 0.3 and complex weight 0.3: best combination in
    # Braun & Tashev, arXiv:2009.12286, section 5; repeated at several resolutions as in Yamamoto
    # et al., arXiv:1910.11480, to penalise artefacts the model's own STFT cannot see.
    # The spectral terms alone cap the output near 25 dB SI-SDR and so damage speech that is almost
    # clean. Two waveform terms repair that: L1 as in FastEnhancer, arXiv:2509.21867, equation 5, and
    # negative SNR with the mixture as threshold, arXiv:2011.00803, equation 4.
    def __init__(
        self,
        exponent: float = 0.3,
        complex_weight: float = 0.3,
        resolutions: tuple = (480, 2048),
        l1_weight: float = 0.1,
        snr_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.exponent = exponent
        self.complex_weight = complex_weight
        self.l1_weight = l1_weight
        self.snr_weight = snr_weight
        self.framings = [(FRAME, HOP), *[(size, size // 4) for size in resolutions]]
        for size, _ in self.framings:
            window = torch.hann_window(size)
            if size == FRAME:
                window = torch.from_numpy(analysis_window(SYMMETRIC_OVERLAP)).float()
            self.register_buffer(f"window_{size}", window / window.norm(), persistent=False)

    def _distance(self, enhanced: Tensor, clean: Tensor, size: int, hop: int) -> Tensor:
        window = getattr(self, f"window_{size}")
        magnitudes, phasors = zip(
            *(
                _compress(torch.fft.rfft(wave.unfold(-1, size, hop) * window), self.exponent)
                for wave in (enhanced, clean)
            ),
            strict=True,
        )
        magnitude_error = (magnitudes[0] - magnitudes[1]).square().mean()
        complex_error = (phasors[0] - phasors[1]).square().sum(-1).mean()
        weight = self.complex_weight
        return (1 - weight) * magnitude_error + weight * complex_error

    def forward(self, enhanced: Tensor, clean: Tensor, noisy: Tensor) -> Tensor:
        """Waves [B, T]; both sides are scaled by the noisy level so loud mixes do not dominate."""
        scale = noisy.square().mean(-1, keepdim=True).sqrt().clamp_min(SCALE_FLOOR)
        enhanced, clean = enhanced / scale, clean / scale
        distances = [self._distance(enhanced, clean, *framing) for framing in self.framings]
        error = enhanced - clean
        floor = 10 ** (-SNR_LIMIT_DB / 10)
        # The noisy power is one after scaling, so this is the error in bels below the mixture.
        error_bels = torch.log10(error.square().mean(-1) + floor)
        return (
            torch.stack(distances).mean()
            + self.l1_weight * error.abs().mean()
            + self.snr_weight * error_bels.mean()
        )
