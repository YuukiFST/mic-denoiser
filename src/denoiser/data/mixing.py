"""How one noisy/clean pair is made, and the train and validation datasets built on it."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from denoiser.data.augment import active_rms, random_colour
from denoiser.data.streams import (
    BLOCK_SECONDS,
    SAMPLE_RATE,
    BlockPool,
    BlockReader,
    Stream,
    load_manifest,
    room_streams,
    stream_probabilities,
    to_float32,
)

SPEECH_WEIGHTS = {"ears": 0.3, "vctk": 0.15, "librivox_en": 0.3, "librivox_pt": 0.25}
NOISE_WEIGHTS = {
    "demand": 0.12,
    "esc50": 0.08,
    "fsd50k": 0.2,
    "dns_freesound": 0.35,
    "dns_audioset": 0.25,
}
SNR_RANGE_DB = (-5.0, 40.0)
SPEECH_ONLY_CHANCE = 0.04
NOISE_ONLY_CHANCE = 0.05
ROOM_CHANCE = 0.5
SECOND_NOISE_CHANCE = 0.4
SPEECH_BAND_LIMIT_CHANCE = 0.25
SILENCE_RMS = 1e-5
PEAK_LIMIT = 0.98
SPEECH_ATTEMPTS = 6

VALIDATION_ITEMS = 300
VALIDATION_SEED = 20_481
VALIDATION_SPECIAL_PERIOD = 30

Draw = Callable[[int], np.ndarray]
Kind = Literal["mix", "speech_only", "noise_only"]


@dataclass(frozen=True)
class Recipe:
    kind: Kind
    snr_db: float
    use_room: bool


def _db(value: float) -> float:
    return 10 ** (value / 20)


def _fit_speech(draw: Draw, rng: np.random.Generator, frames: int) -> np.ndarray:
    """A segment that contains speech, padded with silence when the stream is too short."""
    samples = np.zeros(frames, np.float32)
    for _ in range(SPEECH_ATTEMPTS):
        candidate = draw(frames)
        if active_rms(candidate) < 1e-3:
            continue
        start = int(rng.integers(0, frames - len(candidate) + 1))
        samples[start : start + len(candidate)] = candidate
        break
    return samples


def _fit_noise(draw: Draw, frames: int) -> np.ndarray:
    samples = draw(frames)
    return samples if len(samples) == frames else np.resize(samples, frames)


def _noise_bed(
    draw_noise: Draw, draw_room: Draw | None, rng: np.random.Generator, frames: int
) -> np.ndarray:
    """One or two noise sources at unit active RMS; zeros when the drawn audio is silent."""
    bed = np.zeros(frames, np.float32)
    for index in range(2 if rng.random() < SECOND_NOISE_CHANCE else 1):
        if index == 0 and draw_room is not None:
            # Already coloured by the owner's microphone, which is what the model must learn.
            source = _fit_noise(draw_room, frames)
        else:
            source = random_colour(_fit_noise(draw_noise, frames), rng, band_limit_chance=0.1)
        level = active_rms(source)
        if level > SILENCE_RMS:
            relative_db = 0.0 if index == 0 else rng.uniform(-15, 0)
            bed += source * (_db(relative_db) / level)
    level = active_rms(bed)
    return bed / level if level > 0 else bed


def make_pair(
    recipe: Recipe,
    draw_speech: Draw,
    draw_noise: Draw,
    draw_room: Draw | None,
    rng: np.random.Generator,
    frames: int,
) -> dict[str, torch.Tensor]:
    """`noisy` and the aligned `clean`, both scaled by one factor when the mixture would clip."""
    clean = np.zeros(frames, np.float32)
    noise = np.zeros(frames, np.float32)
    speech_level = _db(np.clip(rng.normal(-27, 8), -50, -12))
    if recipe.kind != "noise_only":
        speech = random_colour(_fit_speech(draw_speech, rng, frames), rng, SPEECH_BAND_LIMIT_CHANCE)
        clean = speech * (speech_level / max(active_rms(speech), SILENCE_RMS))
    if recipe.kind != "speech_only":
        room = draw_room if recipe.use_room else None
        # Without speech the same level and SNR draws still give a realistic noise level.
        noise = _noise_bed(draw_noise, room, rng, frames) * speech_level * _db(-recipe.snr_db)
    noisy = clean + noise
    peak = max(np.abs(noisy).max(), np.abs(clean).max())
    if peak > PEAK_LIMIT:
        noisy, clean = noisy * (PEAK_LIMIT / peak), clean * (PEAK_LIMIT / peak)
    return {
        "noisy": torch.from_numpy(noisy.astype(np.float32)),
        "clean": torch.from_numpy(clean.astype(np.float32)),
    }


class TrainMixtures(IterableDataset):
    """Endless random mixtures; every worker owns its generators and its block pools.

    `seed` fixes the random choices, but when a block gets replaced depends on disk speed, so two
    runs with one seed are similar, not identical.
    """

    def __init__(self, data_dir: Path, segment_frames: int, seed: int):
        self.data_dir, self.segment_frames, self.seed = data_dir, segment_frames, seed
        self.speech, self.noise = load_manifest("train", data_dir)
        self.disk_lock = torch.multiprocessing.get_context("spawn").Lock()

    def _recipe(self, rng: np.random.Generator) -> Recipe:
        roll = rng.random()
        kind: Kind = "mix"
        if roll < SPEECH_ONLY_CHANCE:
            kind = "speech_only"
        elif roll < SPEECH_ONLY_CHANCE + NOISE_ONLY_CHANCE:
            kind = "noise_only"
        return Recipe(kind, rng.uniform(*SNR_RANGE_DB), rng.random() < ROOM_CHANCE)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker = get_worker_info()
        seeds = np.random.SeedSequence([self.seed, worker.id if worker else 0]).spawn(2)
        rng, reader_rng = (np.random.default_rng(seed) for seed in seeds)
        frames = self.segment_frames
        block_frames = max(int(BLOCK_SECONDS * SAMPLE_RATE), 2 * frames)
        speech = BlockPool(
            self.speech, stream_probabilities(self.speech, SPEECH_WEIGHTS), rng, block_frames
        )
        noise = BlockPool(
            self.noise, stream_probabilities(self.noise, NOISE_WEIGHTS), rng, block_frames
        )
        pools = [speech, noise]
        draw_room = None
        if room_recordings := room_streams("train", self.data_dir):
            lengths = np.array([stream.frames for stream in room_recordings], float)
            room = BlockPool(room_recordings, lengths / lengths.sum(), rng, block_frames, slots=8)
            pools.append(room)
            draw_room = room.draw
        reader = BlockReader(pools, reader_rng, self.disk_lock)
        reader.start()
        try:
            while True:
                reader.check()
                yield make_pair(self._recipe(rng), speech.draw, noise.draw, draw_room, rng, frames)
        finally:
            reader.stopping.set()


class ValidationMixtures(Dataset):
    """300 fixed mixtures of held-out material: item `i` depends only on `i` and the files.

    SNRs are evenly spaced over the range, every 15th item is speech only or noise only, and odd
    items use held-out room noise once recordings exist; even items never change.
    """

    def __init__(self, data_dir: Path, segment_frames: int):
        self.segment_frames = segment_frames
        self.speech, self.noise = load_manifest("val", data_dir)
        self.room = room_streams("val", data_dir)
        self.speech_odds = stream_probabilities(self.speech, SPEECH_WEIGHTS)
        self.noise_odds = stream_probabilities(self.noise, NOISE_WEIGHTS)
        order = np.random.default_rng(VALIDATION_SEED).permutation(VALIDATION_ITEMS)
        self.snr_db = np.linspace(*SNR_RANGE_DB, VALIDATION_ITEMS)[order]

    def __len__(self) -> int:
        return VALIDATION_ITEMS

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng([VALIDATION_SEED, index])
        kinds: dict[int, Kind] = {0: "speech_only", VALIDATION_SPECIAL_PERIOD // 2: "noise_only"}
        recipe = Recipe(
            kind=kinds.get(index % VALIDATION_SPECIAL_PERIOD, "mix"),
            snr_db=float(self.snr_db[index]),
            use_room=index % 2 == 1,
        )

        def drawer(streams: list[Stream], odds: np.ndarray | None) -> Draw:
            return lambda frames: to_float32(
                streams[rng.choice(len(streams), p=odds)].random_read(rng, frames)
            )

        return make_pair(
            recipe,
            drawer(self.speech, self.speech_odds),
            drawer(self.noise, self.noise_odds),
            drawer(self.room, None) if self.room else None,
            rng,
            self.segment_frames,
        )


def segment_frames(segment_seconds: float) -> int:
    return round(segment_seconds * SAMPLE_RATE)
