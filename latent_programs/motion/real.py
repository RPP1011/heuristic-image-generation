"""Fetch a deterministic uCO3D preview from the public official examples ZIP.

Run python -m motion.real. Only the ZIP directory, SQLite metadata and eight
selected compressed MP4 members are needed. Frame cameras are the unaligned
uCO3D annotations. Intrinsics apply to the source resolution. The RGB array
resizes the entire frame to 128×128, so its aspect ratio changes. No crop.

Sort the 52 video paths, partition into eight consecutive strata and take
the smallest MP4 per stratum to limit transfer. This favors short or easily
compressed videos. The 12 views per sequence target uniform time, choosing
the nearest of the 200 annotated timestamps and matching video frame.
Azimuth is an estimated sweep of viewing directions, not an object pose.
Its sign depends on the plane basis. A path may reverse or exceed one turn.
"""

import hashlib
import io
import sqlite3
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("cache/motion")
REVISION = "56f6662a6aada86f8da7a6087330ba46e7e48dd3"
URL = f"https://huggingface.co/datasets/facebook/uco3d/resolve/{REVISION}/examples.zip"
SIZE = 9357019517


def _fetch(start, stop):
    if not 0 <= start < stop <= SIZE:
        raise ValueError("invalid archive range")
    for attempt in range(4):
        try:
            request = urllib.request.Request(
                URL, headers={"Range": f"bytes={start}-{stop - 1}"}
            )
            with urllib.request.urlopen(request, timeout=40) as r:
                if (
                    r.status != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {start}-{stop - 1}/{SIZE}"
                ):
                    raise OSError("unexpected byte range")
                payload = r.read(stop - start)
                if len(payload) == stop - start:
                    return payload
        except OSError:
            pass
        time.sleep(1 + attempt)
    raise OSError(f"could not read archive bytes {start}..{stop - 1}")


class _Window(io.BytesIO):
    """An in-memory window with the original ZIP64 absolute offsets."""

    def __init__(self, data, offset):
        super().__init__(data)
        self.offset = offset

    def tell(self):
        return self.offset + super().tell()

    def seek(self, offset, whence=0):
        return self.offset + super().seek(
            offset - self.offset if whence == 0 else offset, whence
        )


def _directory():
    start = SIZE - 262144
    return _fetch(start, SIZE)


def _read(directory, name):
    with zipfile.ZipFile(_Window(directory, SIZE - len(directory))) as z:
        entry = z.getinfo(name)
        if entry.file_size > 128 * 1024**2 or not (
            name == "metadata.sqlite" or name.endswith("/rgb_video.mp4")
        ):
            raise ValueError("unexpected archive member")
        start = entry.header_offset
        end = min(i.header_offset for i in z.infolist() if i.header_offset > start)
        chunks = [
            _fetch(k, min(k + 8 * 1024**2, end)) for k in range(start, end, 8 * 1024**2)
        ]
        z.fp = _Window(b"".join(chunks), start)
        return z.read(entry)  # zipfile verifies CRC on the uncompressed stream


def _select(entries):
    ordered = sorted(
        (i for i in entries if i.filename.endswith("/rgb_video.mp4")),
        key=lambda e: e.filename,
    )
    if len(ordered) < 8:
        raise ValueError("need eight distinct sequences")
    return [
        min(part, key=lambda i: i.compress_size).filename
        for part in np.array_split(ordered, 8)
    ]


def _stage():
    ROOT.mkdir(parents=True, exist_ok=True)
    directory = _directory()
    with zipfile.ZipFile(_Window(directory, SIZE - len(directory))) as z:
        videos = _select(z.infolist())
        crc = {name: z.getinfo(name).CRC for name in ["metadata.sqlite", *videos]}
        print(
            len(videos),
            "members,",
            sum(z.getinfo(v).compress_size for v in videos),
            "compressed video bytes",
            flush=True,
        )

    def save(name):
        path = ROOT / (
            "metadata.sqlite"
            if name == "metadata.sqlite"
            else name.split("/")[-2] + ".mp4"
        )
        if not path.exists() or zlib.crc32(path.read_bytes()) != crc[name]:
            path.write_bytes(_read(directory, name))
        print(name, path.stat().st_size, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(save, ["metadata.sqlite", *videos]))
    return videos


def _angles(rotations):
    # uCO3D uses row-vector world-to-view transforms. The third column is
    # the camera's forward direction in world coordinates. Fit an orbit plane
    # to the direction vectors, then unwrap azimuth in that plane.
    forward = rotations[:, :, 2].astype(float)
    _, _, basis = np.linalg.svd(forward - forward.mean(0), full_matrices=False)
    xy = forward @ basis[:2].T
    angles = np.degrees(np.unwrap(np.arctan2(xy[:, 1], xy[:, 0])))
    return angles - angles[0]


def _camera(rows):
    def unpack(column, dtype="<f4"):
        return np.stack([np.frombuffer(row[column], dtype=dtype) for row in rows])

    rotations = unpack(3).reshape(-1, 3, 3)
    angles = _angles(rotations)
    if not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4):
        raise ValueError("invalid camera rotations")
    return {
        "R": rotations,
        "T": unpack(4),
        "source_hw": unpack(2, "<i4"),
        "focal_length": unpack(5),
        "principal_point": unpack(6),
        "distortion": unpack(7),
        "intrinsics_format": np.array([row[8] for row in rows]),
        "timestamps": np.array([row[1] for row in rows]),
        "frame_numbers": np.array([row[0] for row in rows]),
        "azimuth_deg": angles,
    }


def _locations(timestamps, views=12):
    if len(timestamps) < views or np.any(np.diff(timestamps) < 0):
        raise ValueError("not enough ordered camera timestamps")
    targets = np.linspace(timestamps[0], timestamps[-1], views)
    choice = np.abs(timestamps[:, None] - targets).argmin(axis=0)
    if np.any(np.diff(timestamps[choice]) <= 0):
        raise ValueError("not enough distinct sampled views")
    return choice


def _decode(path, timestamps, sizes):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_ids = np.rint(timestamps * fps).astype(int)
        if not cap.isOpened() or fps <= 0 or np.any(np.diff(frame_ids) <= 0):
            raise ValueError("invalid video")
        images = []
        current = -1
        for k, frame in enumerate(frame_ids):
            while current < frame:
                if not cap.grab():
                    raise ValueError("missing video frame")
                current += 1
            ok, bgr = cap.retrieve()
            if not ok or tuple(sizes[k]) != bgr.shape[:2]:
                raise ValueError("frame size differs from annotation")
            small = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        return np.stack(images), frame_ids, fps
    finally:
        cap.release()


def _sequence(name):
    _, category, sequence_id, _ = name.split("/")
    path = ROOT / (sequence_id + ".mp4")
    db = sqlite3.connect(f"file:{ROOT}/metadata.sqlite?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        rows = db.execute(
            """SELECT frame_number,frame_timestamp,_image_size,
              _viewpoint_R,_viewpoint_T,_viewpoint_focal_length,
              _viewpoint_principal_point,_viewpoint_colmap_distortion_coeffs,
              _viewpoint_intrinsics_format FROM frame_annots
              WHERE sequence_name=? ORDER BY frame_number""",
            (sequence_id,),
        ).fetchall()
    finally:
        db.close()
    camera = _camera(rows)
    choice = _locations(camera["timestamps"])
    selected = {key: value[choice] for key, value in camera.items()}
    rgb, frames, fps = _decode(path, selected["timestamps"], selected["source_hw"])
    span = float(np.ptp(camera["azimuth_deg"]))
    print(category, sequence_id, "span", round(span, 1), frames.tolist(), flush=True)
    return {
        **selected,
        "rgb": rgb,
        "ids": sequence_id,
        "classes": category,
        "frame_indices": frames,
        "fps": fps,
        "span_deg": span,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    names = _stage()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sequences = list(pool.map(_sequence, names))
    result = {key: np.stack([s[key] for s in sequences]) for key in sequences[0]}
    np.savez_compressed(ROOT / "real.npz", **result)
    print(result["rgb"].shape, result["rgb"].dtype, flush=True)


if __name__ == "__main__":
    main()
