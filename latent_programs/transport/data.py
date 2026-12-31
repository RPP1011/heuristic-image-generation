"""Stage only paired RGB, stripping category paths before running any matcher."""

import json
import tarfile
from pathlib import Path

ROOT = Path("run/transport")
ALIGNED = ROOT / "aligned"
CACHE = Path("cache/transport")
SOURCE = "https://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz"
DIGEST = "d145eebe4d7d02ff0b9e2746dd3d72cfcb872df0dcfd6f3227576eb594408809"


def archive():
    from knowledge.fetch import digest, get

    path = get("spair71k.tar.gz", SOURCE, 240000000)
    if digest(path) != DIGEST:
        raise ValueError("unexpected SPair archive")
    return path


def stage():
    import hashlib

    import cv2
    import numpy as np

    from knowledge.fetch import digest
    from quality.data import CACHE as PHOTOS
    from quality.data import sources

    CACHE.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    photos = {}
    with tarfile.open(archive(), "r|gz") as stream:
        for item in stream:
            if not item.isfile():
                continue
            if item.name == "SPair-71k/Layout/large/test.txt":
                data = stream.extractfile(item).read()
                layout = data.decode().splitlines()
            elif item.name.startswith("SPair-71k/JPEGImages/") and item.name.endswith(
                ".jpg"
            ):
                photos[item.name.split("JPEGImages/")[1]] = stream.extractfile(
                    item
                ).read()
    ids = {}
    pairs = []

    def position(name):
        return ids.setdefault(name, len(ids))

    for row in layout:
        pair, folder = row.split(":")
        _, a, b = pair.split("-")
        pairs.append(
            [position(folder + "/" + a + ".jpg"), position(folder + "/" + b + ".jpg")]
        )
    assert len(pairs) == len(set(layout)) == 12234
    decoded = []
    fingerprints = []
    for name in ids:
        image = cv2.imdecode(np.frombuffer(photos[name], np.uint8), cv2.IMREAD_COLOR)
        decoded.append(
            cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        )
        fingerprints.append(hashlib.sha256(photos[name]).hexdigest())
    train = {digest(PHOTOS / (k + ".jpg")) for k in sources()}
    assert not set(fingerprints) & train
    np.save(CACHE / "photos.npy", np.stack(decoded))
    doc = {
        "archive": DIGEST,
        "layout": hashlib.sha256(data).hexdigest(),
        "images": fingerprints,
        "pairs": pairs,
        "array": digest(CACHE / "photos.npy"),
    }
    (ROOT / "split.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(len(ids), len(set(fingerprints)), len(pairs))


if __name__ == "__main__":
    stage()
