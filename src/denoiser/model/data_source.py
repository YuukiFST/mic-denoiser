"""Chooses between the real data package and the synthetic stand-in."""

from collections.abc import Callable
from typing import Literal

from torch.utils.data import DataLoader

from denoiser.model import synthetic_data

DataSource = Literal["auto", "real", "synthetic"]


def _real_builder() -> Callable[..., DataLoader]:
    from denoiser.data import build_dataloader

    return build_dataloader


def resolve_source(source: DataSource) -> Literal["real", "synthetic"]:
    if source != "auto":
        return source
    try:
        _real_builder()
    except ImportError as error:
        # Only the absent package means "synthetic"; a missing dependency of it is a real failure.
        if not (error.name or "").startswith("denoiser.data"):
            raise
        return "synthetic"
    return "real"


def open_loader(source: DataSource, **options) -> DataLoader:
    """`options` are the Contract 4 arguments of `build_dataloader`."""
    if resolve_source(source) == "synthetic":
        return synthetic_data.build_dataloader(**options)
    return _real_builder()(**options)
