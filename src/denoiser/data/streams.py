"""Audio streams on disk and the block pool that feeds random segments without random seeks."""

import json
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile

SAMPLE_RATE = 48_000
DATA_DIR = Path(__file__).resolve().parents[3] / "data"
BLOCK_SECONDS = 40.0
WAV_HEADER_BYTES = 44
ROOM_SOURCE = "room"
ROOM_HELD_OUT_FRACTION = 0.1
MINIMUM_ROOM_SECONDS = 1.0
OWN_VOICE_SOURCE = "own_voice"
OWN_VOICE_DIR = "own_voice/clean"

Split = Literal["train", "val"]


def read_pcm16(path: str, start: int, frames: int) -> np.ndarray:
    """Samples of a prepared mono 16-bit WAV with one disk request.

    `soundfile` reads in small pieces, and between pieces a hard disk shared by several processes
    moves its head away.
    """
    samples = np.empty(frames, np.int16)
    with open(path, "rb", buffering=0) as file:
        file.seek(WAV_HEADER_BYTES + start * samples.itemsize)
        received = file.readinto(samples)
    if received != samples.nbytes:
        raise OSError(f"{path}: {received} bytes at sample {start}, expected {samples.nbytes}")
    return samples


@dataclass(frozen=True)
class Stream:
    """A mono 48 kHz region of an audio file: `frames` samples from sample `start`."""

    path: str
    start: int
    frames: int
    source: str

    def read(self, offset: int, frames: int) -> np.ndarray:
        """Samples from `offset` inside the region, fewer when the region ends.

        Prepared files give int16 and room recordings, stored with 24 bits, float32.
        """
        frames = min(frames, self.frames - offset)
        if self.source != ROOM_SOURCE:
            return read_pcm16(self.path, self.start + offset, frames)
        with soundfile.SoundFile(self.path) as file:
            file.seek(self.start + offset)
            return file.read(frames, dtype="float32", always_2d=True)[:, 0]

    def random_read(self, rng: np.random.Generator, frames: int) -> np.ndarray:
        offset = int(rng.integers(0, max(self.frames - frames, 0) + 1))
        return self.read(offset, frames)


def load_manifest(split: Split, data_dir: Path) -> tuple[list[Stream], list[Stream]]:
    """Speech and noise streams of a split, written by scripts/data/prepare.py."""
    path = data_dir / "processed" / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run `uv run python scripts/data/download.py` and then "
            "`uv run python scripts/data/prepare.py`"
        )
    manifest = json.loads(path.read_text("utf-8"))

    def streams(kind: str) -> list[Stream]:
        return [
            Stream(str(path.parent / entry["path"]), 0, entry["frames"], entry["source"])
            for entry in manifest[kind]
        ]

    return streams("speech"), streams("noise")


def room_streams(split: Split, data_dir: Path) -> list[Stream]:
    """The owner's recordings; the last 10% of each one belongs to validation."""
    streams = []
    for path in sorted((data_dir / "room_noise").glob("*.wav")):
        try:
            info = soundfile.info(path)
        except soundfile.LibsndfileError as error:
            warnings.warn(f"skipping unreadable room recording {path}: {error}", stacklevel=2)
            continue
        if info.samplerate != SAMPLE_RATE:
            warnings.warn(f"skipping {path}: {info.samplerate} Hz, expected 48000", stacklevel=2)
            continue
        boundary = int(info.frames * (1 - ROOM_HELD_OUT_FRACTION))
        start, end = (0, boundary) if split == "train" else (boundary, info.frames)
        if end - start >= MINIMUM_ROOM_SECONDS * SAMPLE_RATE:
            streams.append(Stream(str(path), start, end - start, ROOM_SOURCE))
    return streams


def own_voice_streams(split: Split, data_dir: Path) -> list[Stream]:
    """The owner's cleaned voice recordings, written by scripts/data/own_voice.py.

    Mono 16-bit files like the prepared speech; the last 10% of each one belongs to validation.
    """
    streams = []
    for path in sorted((data_dir / OWN_VOICE_DIR).glob("*.wav")):
        frames = soundfile.info(path).frames
        boundary = int(frames * (1 - ROOM_HELD_OUT_FRACTION))
        start, end = (0, boundary) if split == "train" else (boundary, frames)
        streams.append(Stream(str(path), start, end - start, OWN_VOICE_SOURCE))
    return streams


def stream_probabilities(streams: list[Stream], source_weights: dict[str, float]) -> np.ndarray:
    """Share each source's weight among its streams by the square root of their length.

    Between "every speaker equally often" (repeats the short ones) and "every second equally
    often" (drowns the short ones).
    """
    roots = np.sqrt([stream.frames for stream in streams])
    sources = np.array([stream.source for stream in streams])
    probabilities = np.zeros(len(streams))
    for source in np.unique(sources):
        members = sources == source
        probabilities[members] = source_weights[source] * roots[members] / roots[members].sum()
    return probabilities / probabilities.sum()


class BlockPool:
    """Random segments cut from long blocks held in memory.

    The data drive is a hard disk, which manages about a hundred seeks per second, far fewer than
    the segments training asks for, so each disk read brings a whole block. A block is due for
    replacement after `draws_per_block` segments. `BlockReader` replaces it in the background and
    it keeps serving until then: a busy disk costs some repetition instead of stalling the GPU.
    """

    def __init__(
        self,
        streams: list[Stream],
        probabilities: np.ndarray,
        rng: np.random.Generator,
        block_frames: int,
        slots: int = 24,
        draws_per_block: int = 16,
    ):
        self.streams = streams
        self.cumulative = np.cumsum(probabilities)
        self.rng = rng
        self.block_frames = block_frames
        self.draws_per_block = draws_per_block
        self.blocks: list[np.ndarray] = []
        self.draw_counts = np.zeros(slots, int)

    def urgency(self) -> float:
        """How much the pool needs another block: above 1 while filling, 0 when nothing is due."""
        if len(self.blocks) < len(self.draw_counts):
            return 1e6 * (1 - len(self.blocks) / len(self.draw_counts))
        worst = self.draw_counts.max() / self.draws_per_block
        return worst if worst >= 1 else 0.0

    def read_block(self, rng: np.random.Generator) -> np.ndarray:
        index = np.searchsorted(self.cumulative, rng.random(), side="right")
        stream = self.streams[min(index, len(self.streams) - 1)]
        return stream.random_read(rng, self.block_frames)

    def put(self, block: np.ndarray) -> None:
        if len(self.blocks) < len(self.draw_counts):
            self.blocks.append(block)
            return
        slot = int(self.draw_counts.argmax())
        self.blocks[slot] = block
        self.draw_counts[slot] = 0

    def draw(self, frames: int) -> np.ndarray:
        """A float32 segment, shorter than `frames` only when its whole stream is shorter."""
        slot = int(self.rng.integers(len(self.blocks)))
        block = self.blocks[slot]
        self.draw_counts[slot] += 1
        offset = int(self.rng.integers(0, max(len(block) - frames, 0) + 1))
        return to_float32(block[offset : offset + frames])


class BlockReader(threading.Thread):
    """Background thread that keeps the pools of one worker supplied.

    `disk_lock` is shared by all workers: interleaved reads make a hard disk seek back and forth
    and cut its throughput to a tenth.
    """

    FIRST_BLOCKS = 6
    IDLE_SECONDS = 0.02

    def __init__(self, pools: list[BlockPool], rng: np.random.Generator, disk_lock):
        super().__init__(daemon=True, name="block-reader")
        self.pools, self.rng, self.disk_lock = pools, rng, disk_lock
        self.stopping = threading.Event()
        self.supplied = threading.Event()
        self.error: Exception | None = None

    def run(self) -> None:
        try:
            while not self.stopping.is_set():
                pool = max(self.pools, key=BlockPool.urgency)
                if pool.urgency() == 0:
                    self.stopping.wait(self.IDLE_SECONDS)
                    continue
                with self.disk_lock:
                    block = pool.read_block(self.rng)
                pool.put(block)
                if min(len(p.blocks) for p in self.pools) >= self.FIRST_BLOCKS:
                    self.supplied.set()
        except (OSError, MemoryError, soundfile.SoundFileError) as error:
            self.error = error
            self.supplied.set()

    def check(self) -> None:
        """Wait for the first blocks and surface a read failure in the consuming thread."""
        self.supplied.wait()
        if self.error is not None:
            raise RuntimeError("reading training audio failed") from self.error


def to_float32(samples: np.ndarray) -> np.ndarray:
    return samples.astype(np.float32) / 32768 if samples.dtype == np.int16 else samples.copy()
