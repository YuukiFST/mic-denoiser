"""Download the public speech and noise sets into data/raw/ (resumable, about 35 GB).

    uv run python scripts/data/download.py [dataset ...]

Finished files are skipped and partial ones continue.
Integrity: MD5 or SHA-256 where the source publishes one, the zip CRC for members read out of a
remote archive, the byte size for the DNS Challenge archives.
"""

import argparse
import csv
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remote import download_large, download_small, download_zip_member, http_get, zip_listing

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

DNS5 = "https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_training_dataset"
EARS = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset"
ZENODO_DEMAND = "https://zenodo.org/api/records/1227121/files"
ZENODO_FSD50K = "https://zenodo.org/api/records/4060432/files"
FSD50K_MIRROR = "https://huggingface.co"
FSD50K_REPO = "datasets/Fhrozen/FSD50k"
ESC50 = "https://github.com/karoldvl/ESC-50/archive/master.zip"
ARCHIVE_ORG = "https://archive.org"

# Regular reading in full, a taste of every other style, one three-minute monologue.
EARS_MEMBERS = re.compile(
    r"(freeform_speech_01|(sentences|rainbow)_\d+_regular"
    r"|rainbow_0[1-4]_(loud|fast)|rainbow_0[56]_(slow|lowpitch|highpitch)|rainbow_07_whisper"
    r"|emo_(neutral|amusement|interest|anger|sadness|serenity)_(sentences|freeform)"
    r"|nonverbal_laughter_open|interjection_filler)\.wav$"
)

# OMEETING is left out: its content is intelligible close speech.
DEMAND_ROOMS = [
    "DLIVING",
    "DKITCHEN",
    "DWASHING",
    "OOFFICE",
    "OHALLWAY",
    "PCAFETER",
    "PSTATION",
    "PRESTO",
    "SPSQUARE",
    "STRAFFIC",
    "SCAFE",
    "TCAR",
    "TBUS",
    "TMETRO",
    "NPARK",
    "NFIELD",
]
DEMAND_CHANNELS = ("ch01.wav", "ch09.wav")

FSD50K_WANTED = {
    "Computer_keyboard",
    "Typing",
    "Typewriter",
    "Mechanical_fan",
    "Mechanisms",
    "Printer",
    "Microwave_oven",
    "Writing",
    "Door",
    "Drawer_open_or_close",
    "Cupboard_open_or_close",
    "Sliding_door",
    "Slam",
    "Knock",
    "Tap",
    "Squeak",
    "Tick",
    "Tick-tock",
    "Clock",
    "Telephone",
    "Ringtone",
    "Doorbell",
    "Alarm",
    "Camera",
    "Scissors",
    "Zipper_(clothing)",
    "Crumpling_and_crinkling",
    "Tearing",
    "Packing_tape_and_duct_tape",
    "Keys_jangling",
    "Coin_(dropping)",
    "Thump_and_thud",
    "Walk_and_footsteps",
    "Dishes_and_pots_and_pans",
    "Cutlery_and_silverware",
    "Chink_and_clink",
    "Water_tap_and_faucet",
    "Sink_(filling_or_washing)",
    "Toilet_flush",
    "Frying_(food)",
    "Boiling",
    "Traffic_noise_and_roadway_noise",
    "Car_passing_by",
    "Motorcycle",
    "Bus",
    "Truck",
    "Idling",
    "Siren",
    "Vehicle_horn_and_car_horn_and_honking",
    "Aircraft",
    "Rain",
    "Wind",
    "Thunderstorm",
    "Dog",
    "Bark",
    "Meow",
    "Bird",
    "Buzz",
    "Hiss",
    "Hammer",
    "Drill",
    "Power_tool",
    "Sawing",
}
FSD50K_CLIPS_PER_CLASS = 100
FSD50K_EXCLUDED = {"Human_voice", "Speech", "Music", "Respiratory_sounds"}

LIBRIVOX_FILES_PER_ITEM = 2
LIBRIVOX_ITEMS_PER_SOLO_READER = 2


def download_ears() -> None:
    speakers = [f"p{n:03d}" for n in range(1, 108)]

    def fetch_speaker(speaker: str) -> None:
        marker = RAW / "ears" / speaker / ".complete"
        if marker.exists():
            return
        url = f"{EARS}/{speaker}.zip"
        for member in zip_listing(url):
            if EARS_MEMBERS.search(member.filename):
                name = Path(member.filename).name
                download_zip_member(url, member, RAW / "ears" / speaker / name)
        marker.touch()
        print(f"[ears] {speaker}", flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch_speaker, speakers))
    (RAW / "ears" / ".complete").touch()


def download_dns(blob: str) -> None:
    download_large(f"{DNS5}/{blob}", RAW / "dns5" / Path(blob).name)


def download_dns_noise() -> None:
    for part in ("freesound_000", "freesound_001", "audioset_000"):
        download_dns(f"noise_fullband/datasets_fullband.noise_fullband.{part}.tar.bz2")


def download_demand() -> None:
    def fetch_room(room: str) -> None:
        url = f"{ZENODO_DEMAND}/{room}_48k.zip/content"
        targets = {channel: RAW / "demand" / f"{room}_{channel}" for channel in DEMAND_CHANNELS}
        if all(target.exists() for target in targets.values()):
            return
        for member in zip_listing(url):
            target = targets.get(Path(member.filename).name)
            if target is not None:
                download_zip_member(url, member, target)
        print(f"[demand] {room}", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch_room, DEMAND_ROOMS))


def download_esc50() -> None:
    download_small(ESC50, RAW / "esc50" / "ESC-50-master.zip")
    print("[done] esc50", flush=True)


def fsd50k_selection(ground_truth: Path) -> set[str]:
    """Noise clips without voices or music, up to a quota per wanted class."""
    with zipfile.ZipFile(ground_truth) as archive:
        text = io.TextIOWrapper(archive.open("FSD50K.ground_truth/dev.csv"), "utf-8")
        clips = {row["fname"]: set(row["labels"].split(",")) for row in csv.DictReader(text)}
    selected, taken = set(), Counter()
    for name in sorted(clips, key=lambda name: zlib.crc32(name.encode())):
        wanted = clips[name] & FSD50K_WANTED
        if clips[name] & FSD50K_EXCLUDED:
            continue
        if any(taken[label] < FSD50K_CLIPS_PER_CLASS for label in wanted):
            selected.add(name)
            taken.update(wanted)
    return selected


def fsd50k_mirror_listing() -> dict[str, dict]:
    """Size and SHA-256 of every dev clip on the mirror, following the paged listing."""
    files, cursor = {}, None
    while True:
        query = {"limit": 1000} | ({"cursor": cursor} if cursor else {})
        url = f"{FSD50K_MIRROR}/api/{FSD50K_REPO}/tree/main/clips/dev?"
        page = json.loads(http_get(url + urllib.parse.urlencode(query)))
        fresh = {Path(entry["path"]).stem: entry for entry in page if entry["type"] == "file"}
        files |= fresh
        if len(page) < 1000:
            return files
        cursor = _next_cursor(url + urllib.parse.urlencode(query))


def _next_cursor(url: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
        link = response.headers["Link"]
    target = re.search(r"<([^>]+)>", link)[1]
    return urllib.parse.parse_qs(urllib.parse.urlparse(target).query)["cursor"][0]


def download_fsd50k() -> None:
    folder = RAW / "fsd50k"
    ground_truth = folder / "FSD50K.ground_truth.zip"
    download_small(
        f"{ZENODO_FSD50K}/FSD50K.ground_truth.zip/content",
        ground_truth,
        checksum="md5:ca27382c195e37d2269c4c866dd73485",
    )
    wanted = fsd50k_selection(ground_truth)
    listing = fsd50k_mirror_listing()
    print(f"[fsd50k] {len(wanted)} clips selected, {len(listing)} on the mirror", flush=True)

    def fetch(name: str) -> None:
        entry = listing[name]
        download_small(
            f"{FSD50K_MIRROR}/{FSD50K_REPO}/resolve/main/{entry['path']}",
            folder / "clips" / f"{name}.wav",
            size=entry["size"],
            checksum=f"sha256:{entry['lfs']['oid']}",
        )

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, sorted(wanted & listing.keys())))
    (folder / ".complete").touch()
    print("[done] fsd50k", flush=True)


def librivox_readers(description: str) -> list[str]:
    """Reader names from 'Read in Portuguese by A; B<br', empty when they are not listed."""
    match = re.search(
        r"(?:Read(?: in Portuguese)? by|Gravado por)\s+(.+?)(?:<|\n|\. |$)",
        description,
        re.IGNORECASE,
    )
    if not match or "volunteer" in match[1].lower():
        return []
    names = [name.strip(" .") for name in match[1].split(";")]
    return [name for name in names if 0 < len(name) < 40]


def librivox_item(identifier: str) -> dict:
    """Readers of one archive.org item and the first original MP3s worth taking from it."""
    reply = http_get(f"{ARCHIVE_ORG}/metadata/{identifier}").decode("utf-8", "replace")
    item = json.loads(reply)
    description = item["metadata"].get("description", "")
    if isinstance(description, list):
        description = "\n".join(description)
    originals = [
        {key: file[key] for key in ("name", "size", "md5")}
        for file in item["files"]
        if file["source"] == "original" and file["name"].endswith(".mp3")
    ]
    originals.sort(key=lambda file: file["name"])
    return {
        "identifier": identifier,
        "readers": librivox_readers(description),
        "files": originals[:LIBRIVOX_FILES_PER_ITEM],
    }


def librivox_portuguese_items() -> list[dict]:
    """Items that name their readers, at most a few per solo reader to keep voices balanced."""
    query = urllib.parse.urlencode(
        {
            "q": "collection:librivoxaudio AND (language:por OR language:Portuguese)",
            "fl[]": "identifier",
            "rows": 500,
            "output": "json",
        }
    )
    reply = json.loads(http_get(f"{ARCHIVE_ORG}/advancedsearch.php?{query}"))
    identifiers = sorted(doc["identifier"] for doc in reply["response"]["docs"])
    with ThreadPoolExecutor(4) as pool:
        items = list(pool.map(librivox_item, identifiers))
    selected, solo_count = [], Counter()
    for item in items:
        if not item["readers"]:
            continue
        if len(item["readers"]) == 1:
            reader = item["readers"][0]
            solo_count[reader] += 1
            if solo_count[reader] > LIBRIVOX_ITEMS_PER_SOLO_READER:
                continue
        selected.append(item)
    return selected


def download_librivox_pt() -> None:
    folder = RAW / "librivox_pt"
    index = folder / "index.json"
    if not index.exists():
        folder.mkdir(parents=True, exist_ok=True)
        items = librivox_portuguese_items()
        index.write_text(json.dumps(items, ensure_ascii=False, indent=1), "utf-8")
    selected = json.loads(index.read_text("utf-8"))

    def fetch(job: tuple[str, dict]) -> None:
        identifier, file = job
        download_small(
            f"{ARCHIVE_ORG}/download/{identifier}/{urllib.parse.quote(file['name'])}",
            folder / identifier / file["name"],
            size=int(file["size"]),
            checksum=f"md5:{file['md5']}",
        )
        print(f"[librivox_pt] {file['name']}", flush=True)

    jobs = [(item["identifier"], file) for item in selected for file in item["files"]]
    total = sum(int(file["size"]) for _, file in jobs) / 1e9
    print(f"[librivox_pt] {len(selected)} items, {len(jobs)} files, {total:.2f} GB", flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
    (folder / ".complete").touch()


DATASETS = {
    "demand": download_demand,
    "esc50": download_esc50,
    "fsd50k": download_fsd50k,
    "librivox_pt": download_librivox_pt,
    "dns_noise": download_dns_noise,
    "dns_read_speech": lambda: download_dns("Track1_Headset/read_speech.tgz.partaa"),
    "dns_vctk": lambda: download_dns("Track1_Headset/vctk_wav48_silence_trimmed.tgz.partaa"),
    "ears": download_ears,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(DATASETS)}")
    for name in parser.parse_args().datasets or DATASETS:
        print(f"== {name}", flush=True)
        DATASETS[name]()


if __name__ == "__main__":
    main()
