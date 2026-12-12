"""Public entry point of the data package."""

import os
from typing import Literal

import torch
from torch.utils.data import DataLoader

from denoiser.data.impact import ImpactOptions
from denoiser.data.mixing import (
    ImpactValidationMixtures,
    OwnVoiceValidationMixtures,
    PauseValidationMixtures,
    TrainMixtures,
    ValidationMixtures,
    segment_frames,
)
from denoiser.data.streams import DATA_DIR

LoaderSplit = Literal["train", "val", "val_impact", "val_pause", "val_own"]


def build_dataloader(
    split: LoaderSplit = "train",
    batch_size: int = 32,
    segment_seconds: float = 3.0,
    num_workers: int = 6,
    seed: int = 0,
    impact: dict | None = None,
    validation_rooms: list[str] | None = None,
    own_voice_share: float = 0.0,
) -> DataLoader:
    """Batches of `{"noisy", "clean"}`, float32 `[B, T]` at 48 kHz.

    `train` is infinite. `val` is finite, ignores `seed`, and its last batch may be smaller.
    Room recordings are listed when iteration starts, so new ones need no code change.
    `impact` (the `data.impact` config block) adds impact sounds over speech to training mixtures;
    `validation_rooms` limits `val` to the named room recordings. `val_impact` is a fixed set of
    impacts over held-out speech whose batches also carry `impact`, the impact layer of `noisy`;
    `val_pause` has the speech pausing over a steady noise bed, with the impacts inside the pause.
    `own_voice_share` of the training speech is the owner's own cleaned voice (data/own_voice),
    and `val_own` is their held-out voice under room noise and room impacts.
    """
    frames = segment_frames(segment_seconds)
    if split == "train":
        options = ImpactOptions.parse(impact) if impact is not None else None
        dataset = TrainMixtures(DATA_DIR, frames, seed, options, own_voice_share)
    elif split == "val":
        dataset = ValidationMixtures(DATA_DIR, frames, validation_rooms)
    elif split == "val_impact":
        dataset = ImpactValidationMixtures(DATA_DIR, frames)
    elif split == "val_own":
        dataset = OwnVoiceValidationMixtures(DATA_DIR, frames)
    elif split == "val_pause":
        dataset = PauseValidationMixtures(DATA_DIR, frames, validation_rooms)
    else:
        raise ValueError(
            f"unknown split {split!r}, expected 'train', 'val', 'val_impact', 'val_pause' or 'val_own'"
        )
    # Read by the worker processes when they import numpy and scipy. Each OpenBLAS copy otherwise
    # reserves about 375 MB for threads the workers never use.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
