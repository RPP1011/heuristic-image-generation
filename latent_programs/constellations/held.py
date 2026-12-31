"""Reserve untouched SPair photos for a second, independent evaluation."""

import hashlib
import json
import tarfile

import cv2
import numpy as np

from knowledge.fetch import digest
from quality.data import CACHE as PHOTOS
from quality.data import sources
from transport.data import ROOT as PRIOR
from transport.data import archive

from .data import CACHE, ROOT


def rank(row):
    return hashlib.sha256(("fill-v1/" + row).encode()).digest()


def files(row):
    pair, folder = row.split(":")
    _, a, b = pair.split("-")
    return folder + "/" + a + ".jpg", folder + "/" + b + ".jpg"


def stage():
    cv2.setNumThreads(1)
    photos = {}
    with tarfile.open(archive(), "r|gz") as stream:
        for item in stream:
            if not item.isfile():
                continue
            if item.name == "SPair-71k/Layout/large/trn.txt":
                data = stream.extractfile(item).read()
            elif item.name.startswith("SPair-71k/JPEGImages/") and item.name.endswith(
                ".jpg"
            ):
                photos[item.name.split("JPEGImages/")[1]] = stream.extractfile(
                    item
                ).read()
    hashes = {k: hashlib.sha256(b).hexdigest() for k, b in photos.items()}
    prior = {digest(PHOTOS / (k + ".jpg")) for k in sources()}
    for folder in [PRIOR, ROOT]:
        prior.update(json.loads((folder / "split.json").read_bytes())["images"])
    eligible = [
        row
        for row in data.decode().splitlines()
        if all(hashes[x] not in prior for x in files(row))
    ]
    selected = sorted(eligible, key=rank)[:2048]
    assert len(set(selected)) == 2048
    idx = {}
    pairs = [
        [idx.setdefault(name, len(idx)) for name in files(row)] for row in selected
    ]
    decoded = []
    for k in idx:
        bgr = cv2.imdecode(np.frombuffer(photos[k], np.uint8), cv2.IMREAD_COLOR)
        decoded.append(
            cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        )
    np.save(CACHE / "held.npy", np.stack(decoded))
    doc = {
        "layout": hashlib.sha256(data).hexdigest(),
        "eligible": len(eligible),
        "selection": [rank(row).hex() for row in selected],
        "pairs": pairs,
        "images": [hashes[k] for k in idx],
        "array": digest(CACHE / "held.npy"),
    }
    (ROOT / "held.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(len(eligible), len(idx), len(set(doc["images"])))


if __name__ == "__main__":
    stage()
