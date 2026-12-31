"""Stage eight more uCO3D preview sequences after the 36 earlier subjects.

Run python -m motion.return_data with the four earlier NPZs, cached central
directory and SQLite metadata. Use only the pinned ZIP ranges of selected
videos and segmented probe clouds. Selection depends on compressed size.
"""

import itertools
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import probes, real, unseen

LIMIT = 1_200_000_000


def previous():
    ids, hashes = unseen._previous(orbit=True)
    with np.load(real.ROOT / "orbit.npz", allow_pickle=False) as orbit:
        ids.update(orbit["ids"].tolist())
        hashes.update(orbit["sha256"].tolist())
    if len(ids) != 36 or len(hashes) != 36:
        raise ValueError("expected 36 different earlier videos")
    return ids, hashes


def subset(entries):
    prior, _ = previous()
    choices = sorted(
        (entry.compress_size, entry.filename)
        for entry in entries
        if entry.filename.endswith("/rgb_video.mp4")
        and entry.filename.split("/")[-2] not in prior
    )
    videos = [name for _, name in choices[:8]]
    if len({name.split("/")[-2] for name in videos}) != 8:
        raise ValueError("expected eight new sequences")
    return videos


def verify(result, videos):
    unseen.verify(result, videos, orbit=True)
    ids, hashes = previous()
    if ids.intersection(result["ids"]) or hashes.intersection(result["sha256"]):
        raise ValueError("sequence or video overlaps earlier subjects")
    if len(videos) != 8 or result["rgb"].dtype != np.uint8:
        raise ValueError("unexpected sequence count or image dtype")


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

    download = unseen.Download(LIMIT)

    def load(name):
        seq = name.split("/")[-2]
        is_probe = name.endswith(".ply")
        dest = real.ROOT / (seq + (".ply" if is_probe else ".mp4"))
        with archive() as z:
            entry = z.getinfo(name)
            if entry.file_size > (8_000_000 if is_probe else 128 * 1024**2):
                raise ValueError("unexpected member size")
            if not dest.exists() or zlib.crc32(dest.read_bytes()) != entry.CRC:
                start, end = entry.header_offset, ends[name]
                data = b"".join(
                    download.fetch(k, min(k + unseen.CHUNK, end))
                    for k in range(start, end, unseen.CHUNK)
                )
                z.fp = real._Window(data, start)
                dest.write_bytes(z.read(entry))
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
    verify(result, videos)
    dest = real.ROOT / "return.npz"
    np.savez_compressed(dest, **result)
    print(dest, result["rgb"].shape)


if __name__ == "__main__":
    stage()
