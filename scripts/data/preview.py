"""Write 10 noisy/clean WAV pairs to data/preview/ for listening.

uv run python scripts/data/preview.py [--split val] [--seed 1]
"""

import argparse

import soundfile

from denoiser.data import build_dataloader
from denoiser.data.streams import DATA_DIR, SAMPLE_RATE

PAIRS = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()

    folder = DATA_DIR / "preview"
    folder.mkdir(parents=True, exist_ok=True)
    loader = build_dataloader(
        split=arguments.split,
        batch_size=PAIRS,
        segment_seconds=6.0,
        num_workers=0,
        seed=arguments.seed,
    )
    batch = next(iter(loader))
    for index in range(PAIRS):
        for name in ("noisy", "clean"):
            path = folder / f"{index:02d}_{name}.wav"
            soundfile.write(path, batch[name][index].numpy(), SAMPLE_RATE, subtype="PCM_24")
    print(f"{PAIRS} pairs in {folder}")


if __name__ == "__main__":
    main()
