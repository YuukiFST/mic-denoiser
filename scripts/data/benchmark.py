"""Measure how many training segments per second the loader delivers.

uv run python scripts/data/benchmark.py [--workers 6] [--seconds 60]
"""

import argparse
import time

from denoiser.data import build_dataloader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=60)
    arguments = parser.parse_args()

    started = time.perf_counter()
    batches = iter(build_dataloader(batch_size=arguments.batch_size, num_workers=arguments.workers))
    next(batches)
    print(f"first batch after {time.perf_counter() - started:.1f} s")
    # Filling the block pools costs a disk read per draw, so it is timed apart from steady state.
    fill_started = time.perf_counter()
    for _ in range(6 * arguments.workers):
        next(batches)
    filled = 6 * arguments.workers * arguments.batch_size
    print(f"filling pools: {filled / (time.perf_counter() - fill_started):.0f} segments/s")

    segments, steady_started = 0, time.perf_counter()
    while (elapsed := time.perf_counter() - steady_started) < arguments.seconds:
        segments += len(next(batches)["noisy"])
    print(f"steady state: {segments / elapsed:.0f} segments/s over {elapsed:.0f} s")


if __name__ == "__main__":
    main()
