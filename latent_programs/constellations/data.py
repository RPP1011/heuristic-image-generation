"""Stage only paired RGB, stripping category paths before running any matcher."""

import json
import tarfile
from pathlib import Path

ROOT = Path("run/constellations")
CACHE = Path("cache/constellations")
ALIGNED = ROOT / "aligned"


def stage():
    import hashlib

    import cv2
    import numpy as np

    from knowledge.fetch import digest
    from quality.data import CACHE as PHOTOS
    from quality.data import sources
    from transport.data import DIGEST, archive
    from transport.data import ROOT as EARLIER

    CACHE.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    photos = {}
    with tarfile.open(archive(), "r|gz") as stream:
        for item in stream:
            if not item.isfile():
                continue
            if item.name == "SPair-71k/Layout/large/val.txt":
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
    assert len(pairs) == len(set(layout)) > 0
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
    previous = set(json.loads((EARLIER / "split.json").read_bytes())["images"])
    overlap = [i for i, k in enumerate(fingerprints) if k in previous]
    print("earlier", len(overlap))
    np.save(CACHE / "photos.npy", np.stack(decoded))
    doc = {
        "archive": DIGEST,
        "layout": hashlib.sha256(data).hexdigest(),
        "images": fingerprints,
        "overlap": overlap,
        "pairs": pairs,
        "array": digest(CACHE / "photos.npy"),
    }
    (ROOT / "split.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(len(ids), len(set(fingerprints)), len(pairs))


if __name__ == "__main__":
    stage()
