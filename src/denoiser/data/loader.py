"""Public entry point of the data package."""

import os

import torch
from torch.utils.data import DataLoader

from denoiser.data.mixing import TrainMixtures, ValidationMixtures, segment_frames
from denoiser.data.streams import DATA_DIR, Split


def build_dataloader(
    split: Split = "train",
    batch_size: int = 32,
    segment_seconds: float = 3.0,
    num_workers: int = 6,
    seed: int = 0,
) -> DataLoader:
    """Batches of `{"noisy", "clean"}`, float32 `[B, T]` at 48 kHz.

    `train` is infinite. `val` is finite, ignores `seed`, and its last batch may be smaller.
    Room recordings are listed when iteration starts, so new ones need no code change.
    """
    frames = segment_frames(segment_seconds)
    if split == "train":
        dataset = TrainMixtures(DATA_DIR, frames, seed)
    elif split == "val":
        dataset = ValidationMixtures(DATA_DIR, frames)
    else:
        raise ValueError(f"unknown split {split!r}, expected 'train' or 'val'")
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
