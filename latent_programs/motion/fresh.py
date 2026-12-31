"""Load eight new sequences from the same immutable archive with no image selection."""

import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import probes, real


def stage():
    cv2.setNumThreads(1)
    d = (real.ROOT / "isolate_directory.bin").read_bytes()
    with zipfile.ZipFile(real._Window(d, real.SIZE - len(d))) as z:
        entries = z.infolist()
        old = set(real._select(entries))
        choices = sorted(
            (i.compress_size, i.filename, i.CRC)
            for i in entries
            if i.filename.endswith("/rgb_video.mp4") and i.filename not in old
        )[:8]

    def load(entry):
        _, name, crc = entry
        dest = real.ROOT / (name.split("/")[-2] + ".mp4")
        if not dest.exists() or zlib.crc32(dest.read_bytes()) != crc:
            dest.write_bytes(real._read(d, name))
        return real._sequence(name)

    print("bytes", sum(i[0] for i in choices), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        clips = list(pool.map(load, choices))
    data = {k: np.stack([r[k] for r in clips]) for k in clips[0]}
    if len(set(data["ids"])) != 8:
        raise ValueError("invalid subset")
    probes.fetch(data["ids"])
    np.savez_compressed(real.ROOT / "fresh.npz", **data)


if __name__ == "__main__":
    stage()
