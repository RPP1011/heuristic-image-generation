"""Independent detector readout for development scenes, not a training signal.

Run from latent_programs with python -m clarity.readout. The intended GPU
environment is torch 2.0.1 and torchvision 0.15.2. The matching functions
only need the Python standard library.
"""

import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path("cache/clarity")
BATCH_SIZE = 6
SIDE = 640
THRESHOLD = 0.5


def _inside(predicted, desired):
    left, top, right, bottom = desired
    x1, y1, x2, y2 = predicted
    return left <= (x1 + x2) / 2 <= right and top <= (y1 + y2) / 2 <= bottom


def score(record, detections):
    """Return maximum-cardinality matches for one scene.

    Each detection [name, score, xyxy] may satisfy one same-class target
    containing its center (inclusive boundaries). In ties, earlier targets
    keep priority. Exactness also excludes requested-class detections outside
    all target boxes. Unrequested classes never affect these two measures.
    """
    targets = record["targets"]
    requested = {target["label"] for target in targets}
    kept = [
        [name, confidence, box]
        for name, confidence, box in detections
        if name in requested and confidence >= THRESHOLD
    ]
    candidates = [
        [
            j
            for j, (name, _, box) in enumerate(kept)
            if name == target["label"] and _inside(box, target["box"])
        ]
        for target in targets
    ]
    owner = {}

    def assign(i, visited):
        # An overlapping target may free its current match by switching to
        # another eligible detection. Greedy matching can undercount hits.
        for j in candidates[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owner or assign(owner[j], visited):
                owner[j] = i
                return True
        return False

    hits = [assign(i, set()) for i in range(len(targets))]
    # With unique same-class matches, equal totals imply equality per class.
    return {
        "id": record["id"],
        "variant": record["variant"],
        "hits": hits,
        "exact": all(hits) and len(kept) == len(targets),
        "detections": kept,
    }


def _checkpoint_digest(torch, weights):
    name = Path(urlparse(weights.url).path).name
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / name
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    print(f"checkpoint={weights.url} sha256={sha}", flush=True)
    # Torch Hub can reuse a cached file without rechecking its hash.
    if not sha.startswith(checkpoint.stem.rsplit("-", 1)[-1]):
        raise ValueError("checkpoint digest disagrees with its published URL")


def main(source="manifest.json", dest="readout.json"):
    import torch
    import torchvision
    from PIL import Image
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )
    from torchvision.transforms.functional import to_tensor

    records = json.loads((ROOT / source).read_text())
    print(
        f"torch={torch.__version__} torchvision={torchvision.__version__} "
        f"gpu={torch.cuda.get_device_name()} scenes={len(records)} "
        f"resize={SIDE} batch={BATCH_SIZE} threshold={THRESHOLD}",
        flush=True,
    )
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    names = weights.meta["categories"]
    unknown = {t["label"] for r in records for t in r["targets"]} - set(names)
    if unknown:
        raise ValueError(f"unknown detector categories {sorted(unknown)}")
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=SIDE, max_size=SIDE)
    _checkpoint_digest(torch, weights)
    model.eval().cuda()
    rows = []
    start = time.monotonic()
    with torch.inference_mode():
        for index in range(0, len(records), BATCH_SIZE):
            batch = records[index : index + BATCH_SIZE]
            images = []
            for record in batch:
                path = Path(record["path"])
                if not path.is_file():
                    path = ROOT / path
                with Image.open(path) as image:
                    if image.size != (SIDE, SIDE):
                        raise ValueError(
                            f"unexpected image size {image.size} in {path}"
                        )
                    images.append(to_tensor(image.convert("RGB")))
            outputs = model(list(torch.stack(images).cuda().unbind()))
            for record, output in zip(batch, outputs, strict=True):
                detections = [
                    [names[label], confidence, box]
                    for label, confidence, box in zip(
                        output["labels"].tolist(),
                        output["scores"].tolist(),
                        output["boxes"].tolist(),
                        strict=True,
                    )
                ]
                rows.append(score(record, detections))
            elapsed = time.monotonic() - start
            print(
                f"scored={len(rows)}/{len(records)} elapsed={elapsed:.1f}s", flush=True
            )
    path = ROOT / dest
    path.write_text(json.dumps(rows, allow_nan=False) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
