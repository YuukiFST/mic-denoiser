"""Short impact sounds (typing, clicks, knocks, claps) laid over speech.

The public clips come from data/processed/impact_index.json, written by scripts/data/impact.py.
Room recordings add their own transients, found when training starts, so keyboard and mouse
recordings dropped into data/room_noise/ serve both as room noise and as impacts.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
from scipy.ndimage import median_filter

from denoiser.data.augment import active_rms, random_colour
from denoiser.data.streams import ROOM_SOURCE, SAMPLE_RATE, Split, Stream

INDEX_NAME = "impact_index.json"

# Sampling weight of each family; keyboard, mouse and hand sounds are what passes through today.
FAMILY_WEIGHTS = {"typing": 0.3, "click": 0.15, "hit": 0.25, "desk": 0.15, "furniture": 0.15}
LABEL_FAMILY = {
    "Typing": "typing",
    "keyboard_typing": "typing",
    "mouse_click": "click",
    "Camera": "click",
    "Tick": "click",
    "clock_tick": "click",
    "Clapping": "hit",
    "clapping": "hit",
    "Hands": "hit",
    "Knock": "hit",
    "door_wood_knock": "hit",
    "Tap": "hit",
    "Writing": "desk",
    "Coin_(dropping)": "desk",
    "Keys_jangling": "desk",
    "Cutlery_and_silverware": "desk",
    "Dishes_and_pots_and_pans": "desk",
    "Chink_and_clink": "desk",
    "can_opening": "desk",
    "Drawer_open_or_close": "furniture",
    "Cupboard_open_or_close": "furniture",
    "Slam": "furniture",
    "Thump_and_thud": "furniture",
    "Squeak": "furniture",
    "Door": "furniture",
    "door_wood_creaks": "furniture",
}

# Patterns: isolated hits, a typing-like burst of repeated strokes, a stretch of a clip as is.
PATTERN_ODDS = (0.3, 0.5, 0.2)
SINGLE_EVENTS = (1, 4)
SINGLE_SECONDS = (0.08, 0.5)
BURST_STROKES = (4, 26)
BURST_PROTOTYPES = (1, 4)
BURST_STROKE_SECONDS = (0.06, 0.25)
BURST_INTERVAL_MEDIAN = 0.16  # seconds between keystrokes of steady typing
BURST_INTERVAL_SPREAD = 0.5
BURST_INTERVAL_RANGE = (0.05, 0.6)
BURST_GAIN_DB = (-6.0, 2.0)
STRETCH_SECONDS = (0.5, 3.0)
ONSET_SEARCH_SECONDS = 0.5
PRE_ONSET_SECONDS = 0.005
FADE_IN_FRAMES = SAMPLE_RATE // 2000
FADE_OUT_FRAMES = SAMPLE_RATE // 100
ENERGY_FRAME = SAMPLE_RATE // 400
EVENT_ATTEMPTS = 4
SPEECH_FRAME = SAMPLE_RATE // 100
SPEECH_RANGE_DB = 30.0

# Room transients: a 5 ms frame at least 10 dB over the median of the surrounding 0.5 s and 6 dB
# over the quieter of the two frames before it. Keystrokes and clicks pass; fans and hum do not.
ROOM_FRAME = SAMPLE_RATE // 200
ROOM_FLOOR_FRAMES = 101
ROOM_OVER_FLOOR_DB = 10.0
ROOM_JUMP_DB = 6.0
ROOM_MINIMUM_DB = -75.0
ROOM_REFRACTORY_FRAMES = 12
ROOM_EVENT_SECONDS = 0.4
ROOM_READ_SECONDS = 60
ROOM_MAXIMUM_EVENTS = 20_000

Draw = Callable[[int], np.ndarray]


@dataclass(frozen=True)
class ImpactOptions:
    """The `data.impact` block of a training config."""

    chance: float  # share of speech-plus-noise training mixtures that get an impact layer
    snr_db: tuple[float, float]  # speech peak over impact-layer peak, uniform in this range
    over_speech: float  # share of hits and bursts whose onset falls inside speech
    room_share: float  # share of layers cut from room transients, once any were found
    pause_chance: float = 0.0  # share of speech-plus-noise mixtures whose speech stops for a while

    @classmethod
    def parse(cls, options: dict) -> "ImpactOptions":
        unknown = options.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise KeyError(f"unknown data.impact settings: {sorted(unknown)}")
        low, high = options["snr_db"]
        return cls(
            float(options["chance"]),
            (float(low), float(high)),
            float(options["over_speech"]),
            float(options["room_share"]),
            float(options.get("pause_chance", 0.0)),
        )


def impact_streams(split: Split, data_dir: Path) -> list[Stream]:
    """Public impact clips of a split; `Stream.source` holds the clip's family."""
    path = data_dir / "processed" / INDEX_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `uv run python scripts/data/impact.py`")
    clips = json.loads(path.read_text("utf-8"))["clips"]
    return [
        Stream(
            str(path.parent / clip["path"]),
            clip["start"],
            clip["frames"],
            LABEL_FAMILY[clip["label"]],
        )
        for clip in clips
        if clip["split"] == split
    ]


def room_transients(streams: list[Stream]) -> list[Stream]:
    """Short snippets of room recordings that start just before a sharp transient."""
    events = []
    for stream in streams:
        energy = _frame_energy_db(stream)
        floor = median_filter(energy, ROOM_FLOOR_FRAMES, mode="nearest")
        padded = np.concatenate([energy[:1], energy[:1], energy])
        jump = energy - np.minimum(padded[1:-1], padded[:-2])
        candidates = np.flatnonzero(
            (energy - floor >= ROOM_OVER_FLOOR_DB)
            & (jump >= ROOM_JUMP_DB)
            & (energy >= ROOM_MINIMUM_DB)
        )
        last = -ROOM_REFRACTORY_FRAMES
        length = int(ROOM_EVENT_SECONDS * SAMPLE_RATE)
        for frame in candidates:
            if frame - last < ROOM_REFRACTORY_FRAMES:
                continue
            last = frame
            start = max(int(frame) - 1, 0) * ROOM_FRAME
            if start + length <= stream.frames:
                events.append(Stream(stream.path, stream.start + start, length, ROOM_SOURCE))
    if len(events) > ROOM_MAXIMUM_EVENTS:
        keep = np.random.default_rng(0).choice(len(events), ROOM_MAXIMUM_EVENTS, replace=False)
        events = [events[index] for index in sorted(keep)]
    return events


def _frame_energy_db(stream: Stream) -> np.ndarray:
    levels = []
    chunk = ROOM_READ_SECONDS * SAMPLE_RATE
    with soundfile.SoundFile(stream.path) as file:
        file.seek(stream.start)
        for offset in range(0, stream.frames - ROOM_FRAME + 1, chunk):
            samples = file.read(min(chunk, stream.frames - offset), "float32", always_2d=True)
            usable = len(samples) // ROOM_FRAME * ROOM_FRAME
            frames = samples[:usable, 0].reshape(-1, ROOM_FRAME)
            levels.append(np.einsum("ij,ij->i", frames, frames) / ROOM_FRAME)
    return 10 * np.log10(np.concatenate(levels) + 1e-12)


def speech_activity(clean: np.ndarray) -> np.ndarray:
    """Samples in 10 ms frames within 30 dB of the loudest frame; all False without speech."""
    usable = len(clean) // SPEECH_FRAME * SPEECH_FRAME
    frames = clean[:usable].reshape(-1, SPEECH_FRAME)
    power = np.einsum("ij,ij->i", frames, frames)
    active = (power > 0) & (power >= power.max(initial=0) * 10 ** (-SPEECH_RANGE_DB / 10))
    mask = np.zeros(len(clean), bool)
    mask[:usable] = np.repeat(active, SPEECH_FRAME)
    return mask


@dataclass(frozen=True)
class ImpactSource:
    """Builds one impact layer; public clips get a random microphone colour, room ones do not."""

    draw_public: Draw
    draw_room: Draw | None
    over_speech: float
    room_share: float

    def layer(self, preferred: np.ndarray, rng: np.random.Generator, frames: int) -> np.ndarray:
        """An impact layer at unit peak, zeros when every drawn snippet was silent.

        `preferred` holds the sample positions where `over_speech` of the onsets fall: the speech
        samples, or the samples of a pause in the speech.
        """
        speech = preferred
        from_room = self.draw_room is not None and rng.random() < self.room_share
        draw = self.draw_room if from_room else self.draw_public

        def onset() -> int:
            if len(speech) and rng.random() < self.over_speech:
                return int(speech[rng.integers(len(speech))])
            return int(rng.integers(frames))

        layer = np.zeros(frames, np.float32)
        pattern = rng.choice(len(PATTERN_ODDS), p=PATTERN_ODDS)
        if pattern == 0:
            for _ in range(rng.integers(*SINGLE_EVENTS)):
                _place(layer, _event(draw, rng, rng.uniform(*SINGLE_SECONDS)), onset())
        elif pattern == 1:
            prototypes = [
                _event(draw, rng, rng.uniform(*BURST_STROKE_SECONDS))
                for _ in range(rng.integers(*BURST_PROTOTYPES))
            ]
            position = onset() - int(rng.uniform(0, 0.5) * SAMPLE_RATE)
            for _ in range(rng.integers(*BURST_STROKES)):
                stroke = prototypes[rng.integers(len(prototypes))]
                _place(layer, stroke * 10 ** (rng.uniform(*BURST_GAIN_DB) / 20), position)
                interval = rng.lognormal(np.log(BURST_INTERVAL_MEDIAN), BURST_INTERVAL_SPREAD)
                position += int(np.clip(interval, *BURST_INTERVAL_RANGE) * SAMPLE_RATE)
        else:
            _place(layer, _event(draw, rng, rng.uniform(*STRETCH_SECONDS)), onset())
        if not from_room:
            layer = random_colour(layer, rng, band_limit_chance=0.1).astype(np.float32)
        peak = np.abs(layer).max()
        return layer / peak if peak > 0 else layer


def _event(draw: Draw, rng: np.random.Generator, seconds: float) -> np.ndarray:
    """A snippet starting 5 ms before the loudest 2.5 ms of a short search window."""
    length = int(seconds * SAMPLE_RATE)
    for _ in range(EVENT_ATTEMPTS):
        window = draw(length + int(ONSET_SEARCH_SECONDS * SAMPLE_RATE))
        searched = window[: len(window) - length] if len(window) > length else window
        usable = len(searched) // ENERGY_FRAME * ENERGY_FRAME
        if usable == 0 or active_rms(window) < 1e-4:
            continue
        energy = np.square(searched[:usable]).reshape(-1, ENERGY_FRAME).sum(1)
        start = max(int(energy.argmax()) * ENERGY_FRAME - int(PRE_ONSET_SECONDS * SAMPLE_RATE), 0)
        event = window[start : start + length].astype(np.float32)
        fade_in = min(FADE_IN_FRAMES, len(event))
        fade_out = min(FADE_OUT_FRAMES, len(event))
        event[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)
        event[len(event) - fade_out :] *= np.linspace(1, 0, fade_out, dtype=np.float32)
        return event
    return np.zeros(0, np.float32)


def _place(layer: np.ndarray, event: np.ndarray, position: int) -> None:
    """Adds `event` at `position`, cut where it leaves the segment."""
    start, end = max(position, 0), min(position + len(event), len(layer))
    if end > start:
        layer[start:end] += event[start - position : end - position]
