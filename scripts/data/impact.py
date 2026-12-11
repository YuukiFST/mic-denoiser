"""Collect short impact sounds (typing, clicks, knocks, claps) from the raw public noise sets.

    uv run python scripts/data/impact.py

Reads FSD50K and ESC-50 in data/raw/ and writes data/processed/impact/{train,val}/*.wav plus
data/processed/impact_index.json, which lists every clip with its class and position. The name
stays outside the `*.index.json` pattern, so prepare.py never folds these clips into the noise
manifests; the existing streams and manifests are left as they are.
Clips keep the split prepare.py gave their Freesound original, so validation clips are held out.
"""

import csv
import io
import json
import re
import shutil
import zipfile
from collections import Counter
from collections.abc import Iterator

import numpy as np
from prepare import (
    PROCESSED,
    RAW,
    SAMPLE_RATE,
    StreamFile,
    faded,
    freesound_clip,
    trim_digital_silence,
)

FOLDER = PROCESSED / "impact"
INDEX = PROCESSED / "impact_index.json"
PEAK = 0.9
CLIP_SECONDS = 10.0
PACK_SECONDS = 300

# The first match names the clip's class. FSD50K classes are those of download.py that are short
# hits; a clip also tagged with a continuous sound below is left out, its bed would dominate.
FSD50K_CLASSES = [
    "Typing",
    "Computer_keyboard",
    "Typewriter",
    "Writing",
    "Clapping",
    "Hands",
    "Knock",
    "Tap",
    "Camera",
    "Tick",
    "Keys_jangling",
    "Coin_(dropping)",
    "Cutlery_and_silverware",
    "Dishes_and_pots_and_pans",
    "Chink_and_clink",
    "Drawer_open_or_close",
    "Cupboard_open_or_close",
    "Slam",
    "Thump_and_thud",
    "Squeak",
    "Door",
]
FSD50K_CONTINUOUS = {
    "Sliding_door",
    "Vehicle",
    "Engine",
    "Water",
    "Liquid",
    "Rain",
    "Wind",
    "Mechanical_fan",
    "Microwave_oven",
    "Printer",
    "Alarm",
    "Telephone",
    "Doorbell",
    "Power_tool",
    "Drill",
    "Sawing",
    "Animal",
    "Hiss",
    "Buzz",
    "Frying_(food)",
    "Boiling",
    "Toilet_flush",
    "Walk_and_footsteps",
}
ESC50_CLASSES = {
    32: "keyboard_typing",
    31: "mouse_click",
    22: "clapping",
    30: "door_wood_knock",
    33: "door_wood_creaks",
    34: "can_opening",
    38: "clock_tick",
}

Clip = tuple[str, str, str, np.ndarray]
"""Source, class, split, samples at 48 kHz."""


def fsd50k_labels() -> dict[str, list[str]]:
    labels = {}
    with zipfile.ZipFile(RAW / "fsd50k" / "FSD50K.ground_truth.zip") as archive:
        for part in ("dev", "eval"):
            with archive.open(f"FSD50K.ground_truth/{part}.csv") as file:
                for row in csv.DictReader(io.TextIOWrapper(file, "utf-8")):
                    labels[row["fname"]] = row["labels"].split(",")
    return labels


def fsd50k_impacts() -> Iterator[Clip]:
    labels = fsd50k_labels()
    for path in sorted((RAW / "fsd50k" / "clips").glob("*.wav")):
        tags = set(labels[path.stem])
        label = next((name for name in FSD50K_CLASSES if name in tags), None)
        if label and not tags & FSD50K_CONTINUOUS:
            _, split, samples = freesound_clip(path.stem, path)
            yield "fsd50k", label, split, samples


def esc50_impacts() -> Iterator[Clip]:
    with zipfile.ZipFile(RAW / "esc50" / "ESC-50-master.zip") as archive:
        for name in sorted(archive.namelist()):
            match = re.search(r"/audio/\d-(\d+)-\w+-(\d+)\.wav$", name)
            if match and int(match[2]) in ESC50_CLASSES:
                _, split, samples = freesound_clip(match[1], archive.read(name))
                yield "esc50", ESC50_CLASSES[int(match[2])], split, samples


def main() -> None:
    shutil.rmtree(FOLDER, ignore_errors=True)
    files: dict[str, StreamFile] = {}
    clips = []
    for source, label, split, samples in (*fsd50k_impacts(), *esc50_impacts()):
        samples = trim_digital_silence(samples)[: int(CLIP_SECONDS * SAMPLE_RATE)]
        if len(samples) < SAMPLE_RATE // 10:
            continue
        stream = files.get(split)
        if stream is None or stream.frames >= PACK_SECONDS * SAMPLE_RATE:
            if stream is not None:
                stream.close()
            number = sum(1 for clip in clips if clip["split"] == split and clip["start"] == 0)
            stream = files[split] = StreamFile(FOLDER / split / f"impact_{number:04d}.wav")
        start = stream.frames
        stream.append(faded(samples * (PEAK / np.abs(samples).max())))
        path = stream.path.relative_to(PROCESSED).as_posix()
        clips.append(
            {"split": split, "path": path, "start": start, "frames": len(samples)}
            | {"source": source, "label": label}
        )
    for stream in files.values():
        stream.close()
    INDEX.write_text(json.dumps({"sample_rate": SAMPLE_RATE, "clips": clips}, indent=1), "utf-8")
    seconds: Counter = Counter()
    counts: Counter = Counter()
    for clip in clips:
        key = (clip["source"], clip["label"], clip["split"])
        counts[key] += 1
        seconds[key] += clip["frames"] / SAMPLE_RATE
    for key in sorted(counts):
        print(
            f"{key[0]:<7}{key[1]:<26}{key[2]:<6}{counts[key]:5d} clips {seconds[key] / 60:6.1f} min"
        )
    for split in ("train", "val"):
        total = sum(value for key, value in seconds.items() if key[2] == split)
        print(f"{split}: {sum(c['split'] == split for c in clips)} clips, {total / 60:.1f} min")


if __name__ == "__main__":
    main()
