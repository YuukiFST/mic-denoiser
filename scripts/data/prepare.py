"""Convert data/raw/ into 48 kHz mono 16-bit streams plus one manifest per split.

    uv run python scripts/data/prepare.py [--force SOURCE ...]

Speech becomes one WAV per speaker and noise becomes five-minute WAVs of concatenated clips, so the
loader reads long contiguous blocks: the data drive is a hard disk.
A source already converted is skipped, one not downloaded yet is reported and left out.
"""

import argparse
import io
import json
import os
import re
import shutil
import tarfile
import zipfile
import zlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
import soxr

SAMPLE_RATE = 48_000
DATA = Path(__file__).resolve().parents[2] / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"

# Large sequential reads: on a hard disk shared with downloads, small ones cost a seek each.
ARCHIVE_READ_BYTES = 16 * 1024 * 1024
FADE_FRAMES = SAMPLE_RATE // 200
FRAME = SAMPLE_RATE // 50
DIGITAL_SILENCE = 1e-4
SPEECH_PEAK = 0.5
SPEECH_MARGIN_SECONDS = 0.3
SPEECH_EDGE_RANGE_DB = 45
NOISE_RMS = 0.05
NOISE_PEAK = 0.9
NOISE_PACK_SECONDS = 300
FLUSH_FRAMES = 30 * SAMPLE_RATE
MINIMUM_STREAM_SECONDS = 4.0

SPEECH_VALIDATION_PERCENT = 5
VCTK_VALIDATION_PERCENT = 10
NOISE_VALIDATION_PERCENT = 8
DEMAND_VALIDATION_ROOMS = {"OHALLWAY", "DKITCHEN"}

# Distance between loud speech and the quietest moments. Below it the recording has audible
# background noise, and a noisy target teaches the network to keep noise. Off for the two studio
# sets: VCTK comes with its pauses cut out, so the measure would reject clean sentences.
MINIMUM_SPEECH_TO_FLOOR_DB = {"librivox_en": 42.0, "librivox_pt": 42.0, "vctk": 0.0, "ears": 0.0}
SPEAKER_CAP_SECONDS = {"librivox_en": 480, "librivox_pt": 900, "vctk": 720, "ears": 900}

Clip = tuple[str, str, np.ndarray]
"""Split key (speaker or original recording), split, samples at 48 kHz."""


def split_of(key: str, validation_percent: int) -> str:
    return "val" if zlib.crc32(key.encode()) % 100 < validation_percent else "train"


def decode(data: bytes | Path) -> np.ndarray:
    """48 kHz mono float32; only the first channel, averaging two microphones would comb-filter."""
    source = io.BytesIO(data) if isinstance(data, bytes) else data
    samples, rate = soundfile.read(source, dtype="float32", always_2d=True)
    mono = samples[:, 0]
    return mono if rate == SAMPLE_RATE else soxr.resample(mono, rate, SAMPLE_RATE, "HQ")


def frame_levels_db(samples: np.ndarray) -> np.ndarray:
    frames = samples[: len(samples) // FRAME * FRAME].reshape(-1, FRAME)
    return 10 * np.log10(np.einsum("ij,ij->i", frames, frames) / FRAME + 1e-12)


def trim_digital_silence(samples: np.ndarray) -> np.ndarray:
    audible = np.flatnonzero(np.abs(samples) > DIGITAL_SILENCE)
    return samples[audible[0] : audible[-1] + 1] if len(audible) else samples[:0]


def trim_to_speech(samples: np.ndarray) -> np.ndarray:
    """Drop leading and trailing pauses, keeping a natural 0.3 s margin."""
    samples = trim_digital_silence(samples)
    if len(samples) < FRAME:
        return samples[:0]
    levels = frame_levels_db(samples)
    active = np.flatnonzero(levels > levels.max() - SPEECH_EDGE_RANGE_DB)
    margin = int(SPEECH_MARGIN_SECONDS * SAMPLE_RATE)
    return samples[max(active[0] * FRAME - margin, 0) : (active[-1] + 1) * FRAME + margin]


def speech_to_floor_db(samples: np.ndarray) -> float:
    quiet, loud = np.percentile(frame_levels_db(samples), [3, 95])
    return float(loud - quiet)


def faded(samples: np.ndarray) -> np.ndarray:
    ramp = np.linspace(0, 1, FADE_FRAMES, dtype=np.float32)
    samples = samples.copy()
    samples[:FADE_FRAMES] *= ramp
    samples[-FADE_FRAMES:] *= ramp[::-1]
    return samples


def normalised_noise(samples: np.ndarray) -> np.ndarray:
    level = np.sqrt(np.mean(np.square(samples)))
    return samples * min(NOISE_RMS / level, NOISE_PEAK / np.abs(samples).max())


def tar_members(path: Path) -> Iterator[tuple[str, bytes]]:
    """Files of a tar archive; a `.partaa` prefix of a split archive simply ends early."""
    is_prefix = path.name.endswith(".partaa")
    mode = "r|bz2" if path.name.endswith(".bz2") else "r|gz"
    with (
        path.open("rb", buffering=ARCHIVE_READ_BYTES) as file,
        tarfile.open(fileobj=file, mode=mode, bufsize=ARCHIVE_READ_BYTES) as archive,
    ):
        try:
            for member in archive:
                if member.isfile():
                    yield Path(member.name).name, archive.extractfile(member).read()
        except (tarfile.ReadError, EOFError):
            if not is_prefix:
                raise


# Speech sources


def ears_clips() -> Iterator[Clip]:
    for folder in sorted((RAW / "ears").glob("p*")):
        for path in sorted(folder.glob("*.wav")):
            yield folder.name, split_of(folder.name, SPEECH_VALIDATION_PERCENT), decode(path)


def vctk_clips() -> Iterator[Clip]:
    for name, data in tar_members(RAW / "dns5" / "vctk_wav48_silence_trimmed.tgz.partaa"):
        match = re.match(r"(p\d+|s5)_(\d+)_mic(\d)", name)
        # Both microphones recorded every sentence: alternate them instead of repeating it.
        if match and int(match[2]) % 2 == int(match[3]) - 1:
            yield match[1], split_of(match[1], VCTK_VALIDATION_PERCENT), decode(data)


def librivox_en_clips() -> Iterator[Clip]:
    for name, data in tar_members(RAW / "dns5" / "read_speech.tgz.partaa"):
        reader = re.search(r"reader_(\d+)", name)[0]
        yield reader, split_of(reader, SPEECH_VALIDATION_PERCENT), decode(data)


def librivox_pt_clips() -> Iterator[Clip]:
    """Validation takes every other solo reader who appears in no collection.

    Collections do not say who reads which chapter, so each of their files is its own training
    speaker.
    """
    items = json.loads((RAW / "librivox_pt" / "index.json").read_text("utf-8"))
    in_collections = {
        name for item in items if len(item["readers"]) > 1 for name in item["readers"]
    }
    solo = {item["readers"][0] for item in items if len(item["readers"]) == 1}
    validation = set(sorted(solo - in_collections)[::2])
    for item in items:
        for file in item["files"]:
            readers = item["readers"]
            speaker = readers[0] if len(readers) == 1 else Path(file["name"]).stem
            samples = decode(RAW / "librivox_pt" / item["identifier"] / file["name"])
            split = "val" if speaker in validation else "train"
            for start in range(0, len(samples), 30 * SAMPLE_RATE):
                yield speaker, split, samples[start : start + 30 * SAMPLE_RATE]


# Noise sources


def demand_clips() -> Iterator[Clip]:
    for path in sorted((RAW / "demand").glob("*.wav")):
        room = path.name.split("_")[0]
        yield path.stem, "val" if room in DEMAND_VALIDATION_ROOMS else "train", decode(path)


def freesound_clip(freesound_id: str, data: bytes | Path) -> Clip:
    """ESC-50, FSD50K and part of DNS share Freesound originals, so they share the split key."""
    key = f"freesound:{freesound_id}"
    return key, split_of(key, NOISE_VALIDATION_PERCENT), decode(data)


ESC50_HUMAN_CLASSES = {20, 21, 23, 24, 26, 27, 28, 29}
"""Baby, sneeze, breathing, cough, laughing, brushing teeth, snoring, drinking (see esc50.csv)."""


def esc50_clips() -> Iterator[Clip]:
    with zipfile.ZipFile(RAW / "esc50" / "ESC-50-master.zip") as archive:
        for name in sorted(archive.namelist()):
            match = re.search(r"/audio/\d-(\d+)-\w+-(\d+)\.wav$", name)
            if match and int(match[2]) not in ESC50_HUMAN_CLASSES:
                yield freesound_clip(match[1], archive.read(name))


def fsd50k_clips() -> Iterator[Clip]:
    for path in sorted(
        (RAW / "fsd50k" / "clips").glob("*.wav"), key=lambda p: zlib.crc32(p.name.encode())
    ):
        yield freesound_clip(path.stem, path)


def dns_freesound_clips() -> Iterator[Clip]:
    for part in ("000", "001"):
        archive = RAW / "dns5" / f"datasets_fullband.noise_fullband.freesound_{part}.tar.bz2"
        for name, data in tar_members(archive):
            match = re.search(r"_(\d+)_\d+\.wav$", name)
            yield freesound_clip(match[1] if match else name, data)


def dns_audioset_clips() -> Iterator[Clip]:
    archive = RAW / "dns5" / "datasets_fullband.noise_fullband.audioset_000.tar.bz2"
    for name, data in tar_members(archive):
        yield name, split_of(name, NOISE_VALIDATION_PERCENT), decode(data)


SPEECH_SOURCES = {
    "ears": (ears_clips, "ears/.complete"),
    "vctk": (vctk_clips, "dns5/vctk_wav48_silence_trimmed.tgz.partaa"),
    "librivox_en": (librivox_en_clips, "dns5/read_speech.tgz.partaa"),
    "librivox_pt": (librivox_pt_clips, "librivox_pt/.complete"),
}
NOISE_SOURCES = {
    "demand": (demand_clips, "demand/NFIELD_ch09.wav"),
    "esc50": (esc50_clips, "esc50/ESC-50-master.zip"),
    "fsd50k": (fsd50k_clips, "fsd50k/.complete"),
    "dns_freesound": (
        dns_freesound_clips,
        "dns5/datasets_fullband.noise_fullband.freesound_001.tar.bz2",
    ),
    "dns_audioset": (
        dns_audioset_clips,
        "dns5/datasets_fullband.noise_fullband.audioset_000.tar.bz2",
    ),
}


class StreamFile:
    """One output WAV, written in large pieces so it stays contiguous on the disk."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = soundfile.SoundFile(path, "w", SAMPLE_RATE, 1, "PCM_16")
        self.pending: list[np.ndarray] = []
        self.pending_frames = 0
        self.frames = 0

    def append(self, samples: np.ndarray) -> None:
        self.pending.append(np.rint(samples * 32767).astype(np.int16))
        self.pending_frames += len(samples)
        self.frames += len(samples)
        if self.pending_frames >= FLUSH_FRAMES:
            self.flush()

    def flush(self) -> None:
        if self.pending:
            self.file.write(np.concatenate(self.pending))
        self.pending, self.pending_frames = [], 0

    def close(self) -> None:
        self.flush()
        self.file.close()


def convert_speech(source: str, folder: Path) -> tuple[list[dict], dict]:
    streams: dict[str, StreamFile] = {}
    splits: dict[str, str] = {}
    cap = SPEAKER_CAP_SECONDS[source] * SAMPLE_RATE
    rejected_seconds = 0.0
    for speaker, split, samples in SPEECH_SOURCES[source][0]():
        if speaker in streams and streams[speaker].frames >= cap:
            continue
        samples = trim_to_speech(samples)
        if len(samples) < SAMPLE_RATE:
            continue
        if speech_to_floor_db(samples) < MINIMUM_SPEECH_TO_FLOOR_DB[source]:
            rejected_seconds += len(samples) / SAMPLE_RATE
            continue
        if speaker not in streams:
            safe_name = re.sub(r"[^\w-]+", "_", speaker)
            streams[speaker] = StreamFile(folder / split / f"{safe_name}.wav")
            splits[speaker] = split
        streams[speaker].append(faded(samples * (SPEECH_PEAK / np.abs(samples).max())))
    entries = []
    for speaker, stream in streams.items():
        stream.close()
        if stream.frames >= MINIMUM_STREAM_SECONDS * SAMPLE_RATE:
            entries.append(_entry(stream, splits[speaker], source) | {"speaker": speaker})
        else:
            stream.path.unlink()
    return entries, {"rejected_hours": round(rejected_seconds / 3600, 2)}


def convert_noise(source: str, folder: Path) -> tuple[list[dict], dict]:
    current: dict[str, StreamFile] = {}
    finished: list[tuple[str, StreamFile]] = []
    recordings: dict[str, set[str]] = {"train": set(), "val": set()}
    for key, split, samples in NOISE_SOURCES[source][0]():
        samples = trim_digital_silence(samples)
        if len(samples) < 4 * FADE_FRAMES:
            continue
        recordings[split].add(key)
        if split not in current:
            number = sum(name == split for name, _ in finished)
            current[split] = StreamFile(folder / split / f"{source}_{number:04d}.wav")
        current[split].append(faded(normalised_noise(samples)))
        if current[split].frames >= NOISE_PACK_SECONDS * SAMPLE_RATE:
            finished.append((split, current.pop(split)))
    finished += current.items()
    for _, stream in finished:
        stream.close()
    entries = [_entry(stream, split, source) for split, stream in finished]
    return entries, {"recordings": {split: len(keys) for split, keys in recordings.items()}}


def _entry(stream: StreamFile, split: str, source: str) -> dict:
    """Manifest row; the loader reads samples straight after a plain 44-byte WAV header."""
    if stream.path.stat().st_size != 44 + 2 * stream.frames:
        raise OSError(f"{stream.path}: unexpected WAV layout")
    path = stream.path.relative_to(PROCESSED).as_posix()
    return {"split": split, "path": path, "frames": stream.frames, "source": source}


def convert(source: str) -> None:
    """Convert one source; its index is written last, so an interrupted run starts it over."""
    kind = "speech" if source in SPEECH_SOURCES else "noise"
    folder = PROCESSED / kind / source
    shutil.rmtree(folder, ignore_errors=True)
    entries, details = (convert_speech if kind == "speech" else convert_noise)(source, folder)
    index = {"kind": kind, "entries": entries} | details
    (PROCESSED / f"{source}.index.json").write_text(json.dumps(index, indent=1), "utf-8")


def write_manifests() -> None:
    indexes = [json.loads(p.read_text("utf-8")) for p in sorted(PROCESSED.glob("*.index.json"))]
    for split in ("train", "val"):
        manifest: dict = {"sample_rate": SAMPLE_RATE, "speech": [], "noise": []}
        for index in indexes:
            for entry in index["entries"]:
                if entry["split"] == split:
                    fields = {key: value for key, value in entry.items() if key != "split"}
                    manifest[index["kind"]].append(fields)
        (PROCESSED / f"{split}.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    for index in indexes:
        details = {key: value for key, value in index.items() if key not in ("entries", "kind")}
        for split in ("train", "val"):
            entries = [entry for entry in index["entries"] if entry["split"] == split]
            if entries:
                hours = sum(entry["frames"] for entry in entries) / SAMPLE_RATE / 3600
                print(f"{entries[0]['source']:<14}{split:<6}{len(entries):5d} files {hours:6.2f} h")
        print(f"{'':14}{details}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sources = SPEECH_SOURCES | NOISE_SOURCES
    parser.add_argument("--force", nargs="+", default=[], choices=sources, help="convert again")
    parser.add_argument("--processes", type=int, default=2)
    arguments = parser.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    pending = []
    for source, (_, completion_mark) in sources.items():
        if not (RAW / completion_mark).exists():
            print(f"[missing] {source}: run scripts/data/download.py", flush=True)
        elif source in arguments.force or not (PROCESSED / f"{source}.index.json").exists():
            pending.append(source)
    # Each OpenBLAS copy otherwise reserves about 375 MB in every process for unused threads.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(arguments.processes) as pool:
        for source, _ in zip(pending, pool.map(convert, pending), strict=True):
            print(f"[converted] {source}", flush=True)
    write_manifests()


if __name__ == "__main__":
    main()
