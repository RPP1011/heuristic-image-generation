"""Read the first 128px MOVi-E shards using the official TFDS split."""

import hashlib
import struct
from pathlib import Path

import cv2
import numpy as np
from tfrecord import example_pb2

BASE = "https://storage.googleapis.com/kubric-public/tfds/movi_e/128x128/1.0.0/"
ROOT = Path("cache/motion")


SHA256 = {
    "movi_e-test.tfrecord-00005-of-00064": "1e08973195a99e12fe67eed337e80da9cc44a8334f33c3c2aa7742a7ae6bfb2a",
    "movi_e-test.tfrecord-00003-of-00064": "92bff5d7482eb7a4044b9d9090c71eb95d2dc2d28ed7440428cfd7c635ece45f",
    "movi_e-test.tfrecord-00004-of-00064": "bc148390346fd8fc156c04c8753d195f2f815d4a5c458e4ec6eddb08546f2b67",
    "movi_e-train.tfrecord-00000-of-01024": "0b6162e86425a9247ad114612369a6318dfd373ffc87c3217dc7a88a0109c21e",
    "movi_e-test.tfrecord-00000-of-00064": "cb88fab259df57a4bd3ad714d7e704cb1851d42fd0a7231d6f80782784d40cc2",
    "movi_e-test.tfrecord-00001-of-00064": "dab034895552bdd391cd2cbe4bd79f72f24aad1cbc98d2125e981320005bbc12",
    "movi_e-test.tfrecord-00002-of-00064": "a3fc2651f9d6183719196a4417dd0fa08babd46036579885c54f363afaf2adb1",
}


def name(split, i):
    return f"movi_e-{split}.tfrecord-{i:05d}-of-{1024 if split == 'train' else 64:05d}"


def get(split, i):
    import requests

    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / name(split, i)
    if not path.exists():
        tmp = path.with_name(path.name + ".part")
        with requests.get(BASE + path.name, stream=True, timeout=(20, 90)) as r:
            if r.status_code != 200:
                raise RuntimeError(f"{r.status_code} {path.name}")
            with tmp.open("wb") as f:
                for b in r.iter_content(2**20):
                    f.write(b)
            if "content-length" in r.headers:
                assert tmp.stat().st_size == int(r.headers["content-length"])
        tmp.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.name in SHA256 and digest != SHA256[path.name]:
        raise ValueError(f"unexpected SHA256 for {path}")
    return digest


def decode(buf, eval_only, diagnostic=False):
    f = example_pb2.Example.FromString(buf).features.feature

    def floats(k):
        return np.asarray(f[k].float_list.value)

    def images(k):
        return np.stack(
            [
                cv2.imdecode(np.frombuffer(p, np.uint8), -1)
                for p in f[k].bytes_list.value
            ]
        )

    rgb = images("video")[..., ::-1].copy()
    assert rgb.shape == (24, 128, 128, 3)
    scene = {"rgb": rgb, "id": f["metadata/video_name"].bytes_list.value[0].decode()}
    if eval_only:
        a, b = floats("metadata/forward_flow_range")
        flow = np.asarray(f["forward_flow"].int64_list.value, dtype=np.float32).reshape(
            24, 128, 128, 2
        )
        lo, hi = floats("metadata/depth_range")
        scene.update(
            seg=images("segmentations"),
            flow=(a + flow[..., ::-1] * ((b - a) / 65535)).astype("f"),
            depth=lo + images("depth") * ((hi - lo) / 65535),
            pose=floats("camera/positions").reshape(-1, 3),
            quat=floats("camera/quaternions").reshape(-1, 4),
            focal=float(
                128
                * floats("camera/focal_length")[0]
                / floats("camera/sensor_width")[0]
            ),
            dynamic=np.r_[
                False, np.asarray(f["instances/is_dynamic"].int64_list.value, bool)
            ],
        )
        if diagnostic:
            scene["centers"] = floats("instances/positions").reshape(-1, 24, 3)
            scene["attitudes"] = floats("instances/quaternions").reshape(-1, 24, 4)
            a, b = floats("metadata/backward_flow_range")
            encoded = np.asarray(
                f["backward_flow"].int64_list.value, dtype="f"
            ).reshape(24, 128, 128, 2)
            # MOVi-E encodes current minus previous at current pixels.
            # Negate to get a sampling offset from current to previous.
            scene["back"] = -(a + encoded[..., ::-1] * ((b - a) / 65535)).astype("f")
    return scene


def scenes(split, i, diagnostic=False):
    with (ROOT / name(split, i)).open("rb") as f:
        while header := f.read(12):
            n = struct.unpack("<Q", header[:8])[0]
            if not 0 < n < 40_000_000:
                raise ValueError(n)
            data = f.read(n)
            if len(data) != n or len(f.read(4)) != 4:
                raise EOFError
            yield decode(data, split == "test", diagnostic)


SHARDS = (("train", 0), ("test", 0), ("test", 1))


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=3) as pool:
        print(dict(zip(SHARDS, pool.map(lambda key: get(*key), SHARDS))))
