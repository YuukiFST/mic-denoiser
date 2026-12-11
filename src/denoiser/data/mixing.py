"""How one noisy/clean pair is made, and the train and validation datasets built on it."""

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from denoiser.data.augment import active_rms, random_colour
from denoiser.data.impact import (
    FAMILY_WEIGHTS,
    ImpactOptions,
    ImpactSource,
    impact_streams,
    room_transients,
)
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
IMPACT_VALIDATION_ITEMS = 128
IMPACT_VALIDATION_SEED = 77_023
IMPACT_VALIDATION_SNR_DB = (-5.0, 15.0)

Draw = Callable[[int], np.ndarray]
Kind = Literal["mix", "speech_only", "noise_only"]


@dataclass(frozen=True)
class Recipe:
    kind: Kind
    snr_db: float
    use_room: bool
    impact_snr_db: float | None = None  # speech peak over impact peak; None: no impact layer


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
    impact_source: ImpactSource | None = None,
) -> dict[str, torch.Tensor]:
    """`noisy` and the aligned `clean`, both scaled by one factor when the mixture would clip."""
    noisy, clean, _ = mix(recipe, draw_speech, draw_noise, draw_room, rng, frames, impact_source)
    return {"noisy": torch.from_numpy(noisy), "clean": torch.from_numpy(clean)}


def mix(
    recipe: Recipe,
    draw_speech: Draw,
    draw_noise: Draw,
    draw_room: Draw | None,
    rng: np.random.Generator,
    frames: int,
    impact_source: ImpactSource | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """float32 noisy, clean and the impact layer it holds (zeros without one)."""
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
    impact = np.zeros(frames, np.float32)
    if recipe.impact_snr_db is not None and impact_source is not None:
        layer = impact_source.layer(clean, rng, frames)
        impact = layer * (np.abs(clean).max() * _db(-recipe.impact_snr_db))
        noisy = noisy + impact
    peak = max(np.abs(noisy).max(), np.abs(clean).max())
    if peak > PEAK_LIMIT:
        noisy, clean = noisy * (PEAK_LIMIT / peak), clean * (PEAK_LIMIT / peak)
        impact = impact * (PEAK_LIMIT / peak)
    return noisy.astype(np.float32), clean.astype(np.float32), impact.astype(np.float32)


class TrainMixtures(IterableDataset):
    """Endless random mixtures; every worker owns its generators and its block pools.

    `seed` fixes the random choices, but when a block gets replaced depends on disk speed, so two
    runs with one seed are similar, not identical.
    """

    def __init__(
        self, data_dir: Path, segment_frames: int, seed: int, impact: ImpactOptions | None = None
    ):
        self.data_dir, self.segment_frames, self.seed = data_dir, segment_frames, seed
        self.speech, self.noise = load_manifest("train", data_dir)
        self.disk_lock = torch.multiprocessing.get_context("spawn").Lock()
        self.impact = impact
        if impact is not None:
            # Found once here: every worker would otherwise read all room recordings again.
            self.impact_clips = impact_streams("train", data_dir)
            self.room_impacts = room_transients(room_streams("train", data_dir))
            print(
                json.dumps(
                    {
                        "event": "impact_sources",
                        "public_clips": len(self.impact_clips),
                        "room_transients": len(self.room_impacts),
                    }
                ),
                flush=True,
            )

    def _recipe(self, rng: np.random.Generator) -> Recipe:
        roll = rng.random()
        kind: Kind = "mix"
        if roll < SPEECH_ONLY_CHANCE:
            kind = "speech_only"
        elif roll < SPEECH_ONLY_CHANCE + NOISE_ONLY_CHANCE:
            kind = "noise_only"
        recipe = Recipe(kind, rng.uniform(*SNR_RANGE_DB), rng.random() < ROOM_CHANCE)
        if self.impact is None or kind != "mix" or rng.random() >= self.impact.chance:
            return recipe
        return replace(recipe, impact_snr_db=rng.uniform(*self.impact.snr_db))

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
        impact_source = self._impact_source(pools, rng, block_frames)
        reader = BlockReader(pools, reader_rng, self.disk_lock)
        reader.start()
        try:
            while True:
                reader.check()
                yield make_pair(
                    self._recipe(rng),
                    speech.draw,
                    noise.draw,
                    draw_room,
                    rng,
                    frames,
                    impact_source,
                )
        finally:
            reader.stopping.set()

    def _impact_source(
        self, pools: list[BlockPool], rng: np.random.Generator, block_frames: int
    ) -> ImpactSource | None:
        """Impact pools join `pools`; clips are short, so each block is one clip."""
        if self.impact is None:
            return None
        odds = stream_probabilities(self.impact_clips, FAMILY_WEIGHTS)
        public = BlockPool(self.impact_clips, odds, rng, block_frames, slots=16, draws_per_block=8)
        pools.append(public)
        draw_room = None
        if self.room_impacts:
            uniform = np.full(len(self.room_impacts), 1 / len(self.room_impacts))
            room = BlockPool(
                self.room_impacts, uniform, rng, block_frames, slots=16, draws_per_block=8
            )
            pools.append(room)
            draw_room = room.draw
        return ImpactSource(public.draw, draw_room, self.impact.over_speech, self.impact.room_share)


class ValidationMixtures(Dataset):
    """300 fixed mixtures of held-out material: item `i` depends only on `i` and the files.

    SNRs are evenly spaced over the range, every 15th item is speech only or noise only, and odd
    items use held-out room noise once recordings exist; even items never change.
    """

    def __init__(self, data_dir: Path, segment_frames: int, rooms: list[str] | None = None):
        """`rooms` names the room recordings to use, so the set stays fixed as recordings arrive."""
        self.segment_frames = segment_frames
        self.speech, self.noise = load_manifest("val", data_dir)
        self.room = room_streams("val", data_dir)
        if rooms is not None:
            missing = set(rooms) - {Path(stream.path).name for stream in self.room}
            if missing:
                raise FileNotFoundError(f"validation room recordings not found: {sorted(missing)}")
            self.room = [stream for stream in self.room if Path(stream.path).name in rooms]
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


class ImpactValidationMixtures(Dataset):
    """128 fixed mixtures of held-out speech with held-out public impacts and no other noise.

    Every hit or burst starts inside speech; impact SNRs are evenly spaced over -5 to 15 dB.
    Items also carry `impact`, the impact layer inside `noisy`, so its attenuation can be measured.
    """

    def __init__(self, data_dir: Path, segment_frames: int):
        self.segment_frames = segment_frames
        self.speech, _ = load_manifest("val", data_dir)
        self.speech_odds = stream_probabilities(self.speech, SPEECH_WEIGHTS)
        self.clips = impact_streams("val", data_dir)
        self.clip_odds = stream_probabilities(self.clips, FAMILY_WEIGHTS)
        order = np.random.default_rng(IMPACT_VALIDATION_SEED).permutation(IMPACT_VALIDATION_ITEMS)
        self.snr_db = np.linspace(*IMPACT_VALIDATION_SNR_DB, IMPACT_VALIDATION_ITEMS)[order]

    def __len__(self) -> int:
        return IMPACT_VALIDATION_ITEMS

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng([IMPACT_VALIDATION_SEED, index])

        def drawer(streams: list[Stream], odds: np.ndarray) -> Draw:
            return lambda frames: to_float32(
                streams[rng.choice(len(streams), p=odds)].random_read(rng, frames)
            )

        recipe = Recipe("speech_only", 0.0, False, impact_snr_db=float(self.snr_db[index]))
        source = ImpactSource(drawer(self.clips, self.clip_odds), None, 1.0, 0.0)
        noisy, clean, impact = mix(
            recipe,
            drawer(self.speech, self.speech_odds),
            lambda frames: np.zeros(0, np.float32),
            None,
            rng,
            self.segment_frames,
            source,
        )
        return {
            "noisy": torch.from_numpy(noisy),
            "clean": torch.from_numpy(clean),
            "impact": torch.from_numpy(impact),
        }


def segment_frames(segment_seconds: float) -> int:
    return round(segment_seconds * SAMPLE_RATE)
