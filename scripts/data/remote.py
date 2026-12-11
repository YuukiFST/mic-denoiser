"""Resumable HTTP downloads: parallel ranged files and single members of a remote zip."""

import hashlib
import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK_BYTES = 16 * 1024 * 1024
ATTEMPTS = 8
LOCAL_HEADER_BYTES = 30


def http_get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    """Body of `url`, or of the inclusive byte range; retried because transfers run for hours."""
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for attempt in range(ATTEMPTS):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
            if start is not None and len(body) != end - start + 1:
                raise OSError(f"range returned {len(body)} bytes, expected {end - start + 1}")
            return body
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404) or attempt == ATTEMPTS - 1:
                raise
            time.sleep(60 if error.code == 429 else 2**attempt)
        # MemoryError: a training run starting next to a long download exhausts commit for a moment.
        except (OSError, MemoryError):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def file_digest(path: Path, algorithm: str) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def verify(path: Path, size: int | None, checksum: str | None) -> None:
    """`checksum` is `algorithm:hexdigest`, as published by the source."""
    if size is not None and path.stat().st_size != size:
        raise OSError(f"{path}: {path.stat().st_size} bytes, expected {size}")
    if checksum is None:
        return
    algorithm, expected = checksum.split(":")
    actual = file_digest(path, algorithm)
    if actual != expected:
        raise OSError(f"{path}: {algorithm} {actual}, published {expected}")


def download_small(url: str, target: Path, size: int | None = None, checksum: str | None = None):
    """Download a file that fits in memory; an existing target is already verified."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(http_get(url))
    verify(partial, size, checksum)
    partial.replace(target)


def download_large(url: str, target: Path, checksum: str | None = None, threads: int = 8):
    """Download in parallel ranges; finished ranges are journalled so a restart continues."""
    if target.exists():
        print(f"[skip] {target.name}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url)
    partial = target.with_name(target.name + ".part")
    journal = target.with_name(target.name + ".part.json")
    done: set[int] = set(json.loads(journal.read_text())) if journal.exists() else set()
    if not partial.exists():
        done = set()
        # Not preallocated: Windows would write the whole file with zeros first.
        partial.touch()
    lock = threading.Lock()
    started, fetched = time.monotonic(), 0

    def fetch(index: int) -> None:
        nonlocal fetched
        start = index * CHUNK_BYTES
        body = http_get(url, start, min(size, start + CHUNK_BYTES) - 1)
        with lock:
            with partial.open("r+b") as handle:
                handle.seek(start)
                handle.write(body)
            done.add(index)
            fetched += len(body)
            journal.write_text(json.dumps(sorted(done)))
            if len(done) % 16 == 0:
                rate = fetched / 1e6 / (time.monotonic() - started)
                percent = 100 * min(1.0, len(done) * CHUNK_BYTES / size)
                print(f"[{target.name}] {percent:.0f}% {rate:.1f} MB/s", flush=True)

    pending = [i for i in range(-(-size // CHUNK_BYTES)) if i not in done]
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(fetch, pending))
    verify(partial, size, checksum)
    partial.replace(target)
    journal.unlink()
    print(f"[done] {target.name} {size / 1e9:.2f} GB", flush=True)


class _RangeReader(io.RawIOBase):
    """Seekable view of a remote file, enough for `zipfile` to read the central directory."""

    def __init__(self, url: str):
        self.url, self.size, self.position = url, remote_size(url), 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        buffer[:count] = http_get(self.url, self.position, self.position + count - 1)
        self.position += count
        return count


def zip_listing(url: str) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(io.BufferedReader(_RangeReader(url), 256 * 1024)) as archive:
        return archive.infolist()


def download_zip_member(url: str, member: zipfile.ZipInfo, target: Path) -> None:
    """Fetch one member with a ranged request and check it against the CRC in the archive."""
    if target.exists():
        return
    start = member.header_offset
    header = http_get(url, start, start + LOCAL_HEADER_BYTES - 1)
    name_bytes = int.from_bytes(header[26:28], "little")
    extra_bytes = int.from_bytes(header[28:30], "little")
    data_start = start + LOCAL_HEADER_BYTES + name_bytes + extra_bytes
    body = http_get(url, data_start, data_start + member.compress_size - 1)
    if member.compress_type == zipfile.ZIP_DEFLATED:
        body = zlib.decompress(body, -15)
    if zlib.crc32(body) != member.CRC:
        raise OSError(f"{member.filename}: CRC mismatch")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(body)
    partial.replace(target)
