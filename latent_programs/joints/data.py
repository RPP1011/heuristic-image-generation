"""Range-read only the PARIS/SAPIEN subset of the public ArtGS data archive."""

import io
import json
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path("cache/joints")
URL = "https://huggingface.co/datasets/YuLiu/ArtGS-Dataset/resolve/a61f7f5b8ce7e95ca8baf0c25952e36e6bed1c00/ArtGS_data.zip"
SIZE = 2967207942
PREFIX = "ArtGS_raw_data/paris/sapien/"
DEV = ("laptop_10211", "storage_45135")
FRESH = (
    "USB_100109",
    "blade_103706",
    "foldchair_102255",
    "fridge_10905",
    "oven_101917",
    "scissor_11100",
    "stapler_103111",
    "washer_103776",
)
N = 12
Q = 4


class Window(io.BytesIO):
    def __init__(self, data, offset):
        super().__init__(data)
        self.offset = offset

    def seek(self, pos, whence=0):
        return self.offset + super().seek(
            pos - self.offset if whence == 0 else pos, whence
        )

    def tell(self):
        return self.offset + super().tell()


def fetch(start, end):
    if not 0 <= start < end <= SIZE or end - start > 16000000:
        raise ValueError("unexpected range")
    for attempt in range(4):
        try:
            with requests.get(
                URL,
                headers={"Range": f"bytes={start}-{end - 1}"},
                timeout=35,
                stream=True,
            ) as r:
                if (
                    r.status_code == 206
                    and r.headers.get("Content-Range")
                    == f"bytes {start}-{end - 1}/{SIZE}"
                ):
                    b = r.content
                    if len(b) == end - start:
                        return b
        except requests.RequestException:
            pass
        time.sleep(1 + attempt)
    raise RuntimeError((start, end))


def selected(e, evaluate):
    if e in ("transforms_train.json",):
        return True
    if e.startswith(("start/train/depth/", "end/train/depth/")) and e.endswith(".png"):
        return int(Path(e).stem) < N
    if evaluate:
        if e.startswith("start/train/rgba/") and e.endswith(".png"):
            return int(Path(e).stem) < N
        if e in (
            "transforms_test.json",
            "gt/trans.json",
            "gt/start/start_dynamic_rotate.ply",
            "gt/start/start_static_rotate.ply",
        ):
            return True
        if e.startswith("end/test/rgba/") and e.endswith(".png"):
            return int(Path(e).stem) < Q
    return False


def stage(names, evaluate=False, selector=selected):
    ROOT.mkdir(parents=True, exist_ok=True)
    index = ROOT / "tail"
    if not index.exists():
        index.write_bytes(fetch(SIZE - 2000000, SIZE))
    data = index.read_bytes()

    def directory():
        return zipfile.ZipFile(Window(data, SIZE - len(data)))

    pieces = []
    with directory() as z:
        items = sorted(z.infolist(), key=lambda x: x.header_offset)
        for n, entry in enumerate(items):
            path = entry.filename
            if not path.startswith(PREFIX) or entry.is_dir():
                continue
            scene, e = path[len(PREFIX) :].split("/", 1)
            if (
                scene not in names
                or not selector(e, evaluate)
                or (not evaluate and "/rgba/" in e)
            ):
                continue
            if ".." in Path(e).parts or e.startswith("/") or entry.file_size > 16000000:
                raise ValueError(path)
            dest = ROOT / scene / e
            if dest.exists() and zlib.crc32(dest.read_bytes()) == entry.CRC:
                continue
            start = entry.header_offset
            end = items[n + 1].header_offset if n + 1 < len(items) else z.start_dir
            if (
                pieces
                and start - pieces[-1][1] < 5000
                and end - pieces[-1][0] <= 8000000
            ):
                pieces[-1][1] = end
                pieces[-1][2].append((path, dest))
            else:
                pieces.append([start, end, [(path, dest)]])

    def save(part):
        first, last, files = part
        raw = fetch(first, last)
        with directory() as z:
            z.fp = Window(raw, first)
            for path, dest in files:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(path))

    print(len(pieces), "ranges", sum(e - s for s, e, _ in pieces), "bytes", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(save, pieces))


def frames(name, state, split="train", n=N, color=True):
    base = ROOT / name
    meta = json.loads((base / f"transforms_{split}.json").read_text())
    cameras = {
        Path(row["file_path"]).with_suffix("").as_posix(): row["transform_matrix"]
        for row in meta["frames"]
    }
    for i in range(n):
        key = f"{state}/{split}/rgba/{i:04d}"
        im = cv2.imread(str(base / (key + ".png")), -1) if color else None
        depth = None
        if split == "train":
            depth = cv2.imread(str(base / (key.replace("rgba", "depth") + ".png")), -1)
            if depth is None or (color and depth.shape != im.shape[:2]):
                raise ValueError(key)
        focal = (
            (im if color else depth).shape[1] / 2 / np.tan(meta["camera_angle_x"] / 2)
        )
        yield im, np.asarray(cameras[key]), focal, depth


if __name__ == "__main__":
    stage(DEV, True)
    stage(FRESH, True)
