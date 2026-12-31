"""Stage only the four closed source intervals, retaining calibration for gap queries."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from . import arc_data
from . import view3d as v

CACHE = v.ROOT / "interval"
SPLITS = ("return", "real", "fresh", "unseen", "orbit")
PAIRS = np.asarray(v.SOURCE).reshape(4, 2)
TARGET = list(v.TARGET)


def _shield(seq, split):
    if split not in ("real", "fresh", "unseen"):
        return np.empty(0, int)
    with np.load(v.ROOT / "shield.npz") as h:
        (i,) = np.flatnonzero(h["ids"] == seq)
        return h["frame_indices"][i, TARGET]


def _indices(all_ids, original, shield):
    """Use physical video indices, checking even the unsampled gaps within arcs."""
    if np.any(np.diff(all_ids) <= 0) or np.any(np.diff(original) <= 0):
        raise ValueError("unordered or repeated physical frames")
    ix = np.searchsorted(all_ids, original)
    if np.any(ix == len(all_ids)) or not np.array_equal(all_ids[ix], original):
        raise ValueError("missing original frame")
    edges = original[PAIRS]
    for queries in (original[TARGET], shield):
        if not len(queries):
            continue
        if (
            len(queries) != 4
            or not np.isin(queries, all_ids).all()
            or np.any(queries <= edges[:, 1])
            or np.any(queries[:-1] >= edges[1:, 0])
        ):
            raise ValueError("query outside reserved gap")
    if np.intersect1d(shield, original).size:
        raise ValueError("duplicate shield frame")
    return [np.arange(a, b + 1) for a, b in ix[PAIRS]]


def _decode(path, meta, ids, idx, endpoint_rgb, fps):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != fps:
            raise ValueError("invalid video or FPS")
        pos = -1
        gray = np.empty((len(idx), 256, 256), np.uint8)
        for j, k in enumerate(idx):
            while pos < ids[k]:
                if not cap.grab():
                    raise EOFError(path)
                pos += 1
            ok, bgr = cap.retrieve()
            if not ok or bgr.shape[:2] != tuple(meta["source_hw"][k]):
                raise ValueError("frame size differs from metadata")
            if pos in endpoint_rgb:
                small = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
                np.testing.assert_array_equal(small[..., ::-1], endpoint_rgb[pos])
            small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
            gray[j] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return gray
    finally:
        cap.release()


def stage(split, i):
    """Check source endpoints against original RGB, then atomically publish the cache."""
    with np.load(v.ROOT / (split + ".npz")) as data:
        seq = str(data["ids"][i])
        video = v.ROOT / (seq + ".mp4")
        with video.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != str(data["sha256"][i]):
            raise ValueError("wrong video digest")
        fps = float(data["fps"][i])
        meta = arc_data.samples(seq, *data["frame_numbers"][i, [0, -1]])
        ids = np.rint(meta["timestamps"] * fps).astype(int)
        original = data["frame_indices"][i]
        shield = _shield(seq, split)
        arcs = _indices(ids, original, shield)
        source = list(v.SOURCE)
        for key, z in meta.items():
            if key != "azimuth_deg":
                np.testing.assert_array_equal(
                    z[np.searchsorted(ids, original[source])], data[key][i, source]
                )
        endpoint_rgb = dict(zip(original[source], data["rgb"][i, source], strict=True))
    path = CACHE / (seq + ".npz")
    if path.exists():
        # Resume only complete archives with the same video and annotations.
        with np.load(path) as prev:
            np.testing.assert_array_equal(prev["frame_indices"], ids)
            np.testing.assert_array_equal(prev["shield"], shield)
            for k, z in meta.items():
                np.testing.assert_array_equal(prev[k], z)
        read(split, i)
        return path
    idx = np.concatenate(arcs)
    gray = _decode(video, meta, ids, idx, endpoint_rgb, fps)
    CACHE.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
        np.savez(
            tmp,
            gray=gray,
            frame_indices=ids,
            original=original,
            shield=shield,
            fps=fps,
            sha256=digest,
            **meta,
        )
    Path(tmp.name).replace(path)
    return path


def read(split, i):
    """Read a staged archive. All cameras use the original 128-pixel convention."""
    with np.load(v.ROOT / (split + ".npz")) as data:
        seq = str(data["ids"][i])
        original = data["frame_indices"][i]
        digest = str(data["sha256"][i])
    with np.load(CACHE / (seq + ".npz")) as f:
        ids = f["frame_indices"]
        np.testing.assert_array_equal(f["original"], original)
        if str(f["sha256"]) != digest:
            raise ValueError("stale interval archive")
        arcs = _indices(ids, original, f["shield"])
        batch = {
            k: f[k][None]
            for k in (
                "source_hw",
                "R",
                "T",
                "focal_length",
                "principal_point",
                "distortion",
            )
        }
        gray = f["gray"]
    if gray.shape != (sum(map(len, arcs)), 256, 256) or gray.dtype != np.uint8:
        raise ValueError("invalid grayscale archive")
    clips = np.split(gray, np.cumsum(list(map(len, arcs)))[:-1])
    return [
        (frames, [v.camera(batch, 0, k) for k in idx], ids[idx])
        for frames, idx in zip(clips, arcs, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(v.ROOT / (args.split + ".npz")) as f:
        n = len(f["ids"])
    with ThreadPoolExecutor(args.workers) as pool:
        for i, path in enumerate(pool.map(lambda i: stage(args.split, i), range(n))):
            print(args.split, i, path, flush=True)


if __name__ == "__main__":
    main()
