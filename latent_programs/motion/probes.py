"""Evaluation clicks from the uCO3D preview's separate segmented point clouds."""

import itertools
import zipfile
import zlib

import cv2
import numpy as np

from . import real

ROOT = real.ROOT


def fetch(ids):
    path = ROOT / "isolate_directory.bin"
    if not path.exists():
        path.write_bytes(real._directory())
    d = path.read_bytes()
    with zipfile.ZipFile(real._Window(d, real.SIZE - len(d))) as archive:
        entries = sorted(archive.infolist(), key=lambda e: e.header_offset)
        for item, other in itertools.pairwise(entries):
            if not item.filename.endswith("/segmented_point_cloud.ply"):
                continue
            seq = item.filename.split("/")[-2]
            if seq not in ids:
                continue
            dest = ROOT / (seq + ".ply")
            if dest.exists() and zlib.crc32(dest.read_bytes()) == item.CRC:
                continue
            start = item.header_offset
            if other.header_offset - start > 4000000 or item.file_size > 8000000:
                raise ValueError("unexpected PLY member")
            archive.fp = real._Window(real._fetch(start, other.header_offset), start)
            dest.write_bytes(archive.read(item))


def read(seq):
    header, b = (ROOT / (seq + ".ply")).read_bytes().split(b"end_header\n", 1)
    lines = header.decode().splitlines()
    if lines[:2] != ["ply", "format binary_little_endian 1.0"] or lines[3:] != [
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]:
        raise ValueError("unexpected layout")
    pts = np.frombuffer(b, dtype=[("p", "<f4", (3,)), ("rgb", "u1", (3,))])["p"]
    if len(pts) != int(lines[2].split()[-1]):
        raise ValueError("bad vertex count")
    return pts


def projection(points, cam, radius):
    uv, z = cam.project(points)
    keep = (z > 0) & (uv >= 1).all(1) & (uv < 127).all(1)
    buf = np.full((128, 128), np.inf, "f")
    # Reject distant projections before casting. Behind-camera coordinates can
    # be much larger than int64 and are never valid buffer indices.
    x, y = np.rint(np.where(keep[:, None], uv, 0)).astype(int).T
    np.minimum.at(buf, (y[keep], x[keep]), z[keep])
    near = cv2.erode(buf, np.ones((3, 3), np.uint8))
    return uv, keep & (z - near[y, x] < 0.015 * radius)


def clicks(points, camera, targets, radius):
    start, ok = projection(points, camera, radius)
    uv, vis = zip(*(projection(points, c, radius) for c in targets), strict=True)
    vis = np.stack(vis)
    idx = np.flatnonzero(ok & (vis.sum(0) >= 2))
    if not len(idx):
        return []
    xy = start[idx]
    chosen = [idx[np.linalg.norm(xy - np.median(xy, 0), axis=1).argmin()]]
    for _ in range(5):
        dist = np.linalg.norm(xy[:, None] - start[chosen], axis=-1).min(1)
        if dist.max() < 4:
            break
        chosen.append(idx[dist.argmax()])
    return [(start[i], np.stack(uv)[:, i], vis[:, i]) for i in chosen]


if __name__ == "__main__":
    with np.load(ROOT / "real.npz") as data:
        fetch(data["ids"])
        for seq in data["ids"]:
            print(seq, len(read(seq)))
