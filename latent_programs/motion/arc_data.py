"""Load the same first short orbit as short_arc at two RGB resolutions."""

import sqlite3
from pathlib import Path

import cv2
import numpy as np

from . import real
from . import view3d as v

CACHE = Path("cache/trackset")


def samples(seq, first, last):
    db = sqlite3.connect(f"file:{v.ROOT}/metadata.sqlite?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        rows = db.execute(
            """SELECT frame_number,frame_timestamp,_image_size,
              _viewpoint_R,_viewpoint_T,_viewpoint_focal_length,
              _viewpoint_principal_point,_viewpoint_colmap_distortion_coeffs,
              _viewpoint_intrinsics_format FROM frame_annots
              WHERE sequence_name=? AND frame_number BETWEEN ? AND ?
              ORDER BY frame_number""",
            (seq, int(first), int(last)),
        ).fetchall()
    finally:
        db.close()
    data = real._camera(rows)
    _, idx = np.unique(data["timestamps"], return_index=True)
    return {k: z[idx] for k, z in data.items()}


def decode(seq, meta):
    cap = cv2.VideoCapture(str(v.ROOT / (seq + ".mp4")))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        ids = np.rint(meta["timestamps"] * fps).astype(int)
        if not cap.isOpened() or fps <= 0 or np.any(np.diff(ids) <= 0):
            raise ValueError("invalid clip")
        current = -1
        low, high = [], []
        for j, n in enumerate(ids):
            while current < n:
                if not cap.grab():
                    raise ValueError("missing video frame")
                current += 1
            ok, frame = cap.retrieve()
            if not ok or tuple(meta["source_hw"][j]) != frame.shape[:2]:
                raise ValueError("invalid source size")
            for side, images in [(128, low), (512, high)]:
                small = cv2.resize(frame, (side, side), interpolation=cv2.INTER_AREA)
                images.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        return np.stack(low), np.stack(high), ids
    finally:
        cap.release()


def read(data, i):
    seq = str(data["ids"][i])
    meta = samples(seq, *data["frame_numbers"][i, :2])
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / (seq + ".npz")
    if not path.exists():
        low, high, ids = decode(seq, meta)
        np.savez(path, low=low, high=high, ids=ids)
    with np.load(path) as f:
        low, high, ids = f["low"], f["high"], f["ids"]
    np.testing.assert_array_equal(ids[[0, -1]], data["frame_indices"][i, :2])
    np.testing.assert_array_equal(
        low[[0, -1]],
        np.stack([cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in data["rgb"][i, :2]]),
    )
    if len(ids) != len(meta["timestamps"]) or ids.max() >= data["frame_indices"][i, 2]:
        raise ValueError("incorrect source interval")
    batch = {k: a[None] for k, a in meta.items()}
    return low, high, [v.camera(batch, 0, j) for j in range(len(ids))], ids
