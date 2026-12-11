from pathlib import Path

import torch

from denoiser.model.network import Denoiser, ModelConfig


def load_model(path: Path, device: str = "cpu") -> tuple[Denoiser, dict]:
    """Model in eval mode plus the raw checkpoint dictionary written by `denoiser.train`."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = Denoiser(ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint
