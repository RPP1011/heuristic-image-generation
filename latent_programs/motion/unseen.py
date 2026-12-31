"""Stage a held-out uCO3D group after motion.real and motion.fresh.

Only the pinned ZIP's cached directory, metadata, RGB videos and separate
segmented probe clouds are needed. Selection uses compressed video size.
"""

import itertools
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import probes, real

LIMIT = 600_000_000
CHUNK = 8 * 1024**2


class Download:
    """Bound archive byte requests across workers, including failed reads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reserved = 0
        self.received = 0

    def fetch(self, start, stop):
        if not 0 <= start < stop <= real.SIZE:
            raise ValueError("invalid ZIP bounds")
        size = stop - start
        for attempt in range(4):
            with self.lock:
                if self.reserved + size > LIMIT:
                    raise RuntimeError("600 MB range budget exhausted")
                self.reserved += size
            try:
                request = urllib.request.Request(
                    real.URL, headers={"Range": f"bytes={start}-{stop - 1}"}
                )
                with urllib.request.urlopen(request, timeout=40) as response:
                    expected = f"bytes {start}-{stop - 1}/{real.SIZE}"
                    if (
                        response.status != 206
                        or response.headers.get("Content-Range") != expected
                    ):
                        raise OSError("incorrect byte range")
                    data = response.read(size)
                    with self.lock:
                        self.received += len(data)
                    if len(data) == size:
                        return data
            except OSError as err:
                print(
                    "retry", start, getattr(err, "code", type(err).__name__), flush=True
                )
            time.sleep(1 + attempt)
        raise OSError(f"archive range unavailable at {start}")


def subset(entries):
    prior = set()
    for name in ("real", "fresh"):
        with np.load(real.ROOT / f"{name}.npz", allow_pickle=False) as data:
            prior.update(data["ids"].tolist())
    if len(prior) != 16:
        raise ValueError("expected 16 earlier sequences")
    videos = sorted(
        (item.compress_size, item.filename)
        for item in entries
        if item.filename.endswith("/rgb_video.mp4")
        and item.filename.split("/")[-2] not in prior
    )
    selected = [name for _, name in videos[:8]]
    ids = {name.split("/")[-2] for name in selected}
    if len(ids) != 8 or prior.intersection(ids):
        raise ValueError("expected eight new sequences")
    return selected


def stage():
    cv2.setNumThreads(1)
    directory = (real.ROOT / "isolate_directory.bin").read_bytes()

    def archive():
        return zipfile.ZipFile(real._Window(directory, real.SIZE - len(directory)))

    with archive() as z:
        videos = subset(z.infolist())
        names = [
            v.replace("rgb_video.mp4", "segmented_point_cloud.ply") for v in videos
        ] + videos
        entries = sorted(z.infolist(), key=lambda e: e.header_offset)
        ends = {a.filename: b.header_offset for a, b in itertools.pairwise(entries)}
        ends[entries[-1].filename] = z.start_dir
        if (
            zlib.crc32((real.ROOT / "metadata.sqlite").read_bytes())
            != z.getinfo("metadata.sqlite").CRC
        ):
            raise ValueError("cached metadata mismatch")
        planned = sum(ends[v] - z.getinfo(v).header_offset for v in names)
        if planned > LIMIT:
            raise ValueError("archive selection exceeds budget")
        print("planned", planned, flush=True)
    download = Download()

    def load(name):
        seq = name.split("/")[-2]
        is_probe = name.endswith(".ply")
        dest = real.ROOT / (seq + (".ply" if is_probe else ".mp4"))
        with archive() as z:
            e = z.getinfo(name)
            if e.file_size > (8_000_000 if is_probe else 128 * 1024**2):
                raise ValueError("unexpected member size")
            if not dest.exists() or zlib.crc32(dest.read_bytes()) != e.CRC:
                start, end = e.header_offset, ends[name]
                data = b"".join(
                    download.fetch(k, min(k + CHUNK, end))
                    for k in range(start, end, CHUNK)
                )
                z.fp = real._Window(data, start)
                dest.write_bytes(z.read(e))
        if is_probe:
            xyz = probes.read(seq)
            if not len(xyz) or not np.isfinite(xyz).all():
                raise ValueError("invalid probe cloud")
            print(seq, len(xyz), "probe points", flush=True)
            return None
        return real._sequence(name)

    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            clips = [row for row in pool.map(load, names) if row is not None]
    finally:
        print(
            "archive bytes read",
            download.received,
            "reserved",
            download.reserved,
            flush=True,
        )
    result = {k: np.stack([row[k] for row in clips]) for k in clips[0]}
    if result["ids"].tolist() != [v.split("/")[-2] for v in videos] or result[
        "rgb"
    ].shape != (8, 12, 128, 128, 3):
        raise ValueError("unexpected sequence order or view count")
    np.savez_compressed(real.ROOT / "unseen.npz", **result)


if __name__ == "__main__":
    stage()
