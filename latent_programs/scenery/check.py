"""Measure detector interference and exact edit locality on context plates."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from scenery.model import SceneModel

ROOT = Path("cache/scenery/check")
SIDE = 448


def draw():
    model = SceneModel()
    ROOT.mkdir(exist_ok=True, parents=True)
    records = []

    def emit(tag, image, meta):
        sha = hashlib.sha256(image.tobytes()).hexdigest()
        image.save(ROOT / (tag + ".png"), compress_level=1)
        records.append({"tag": tag, "sha": sha, **meta})

    outside = 0
    for key, r in model.plates.items():
        donor = model.backgrounds["d" + key].astype(int)
        missing = (
            np.unpackbits(model.backgrounds["m" + key]).reshape(64, 64).astype(bool)
        )
        assert not missing[tuple(donor.transpose(2, 0, 1))].any()
        p = {"resolution": SIDE, "scene": {"photo": int(key)}}
        emit(
            "plate-" + key,
            model.backdrop(p),
            {"photo": int(key), "group": r["context"]},
        )
    for i, name in enumerate(sorted(model.classes)):
        seed = 7340 + i
        p = model.compile("a " + name, seed)
        if "scene" not in p:
            continue
        assert len(p["layers"]) == 1 and p["layers"][0]["label"] == name
        p["resolution"] = SIDE
        r = p["layers"][0]
        assert model.classes[name] and str(p["scene"]["photo"]) not in {
            str(a["image"]) for a in model.classes[name]
        }
        q = deepcopy(p)
        del q["scene"]
        plain = model.render(q)
        raw = model.backdrop(p)
        image, trace = model.draw(p)
        x, y, u, v = trace[0]["support_box"]
        change = np.any(np.asarray(image) != np.asarray(raw), axis=-1)
        assert change.any()
        # Bound changes independently of the returned support. Contact blur has
        # width <= 23% of the sprite width and height <= 12% of its height,
        # plus a few pixels at the minimum filter radius.
        size = np.asarray(r["size"]) * SIDE
        pos = np.asarray(r["center"]) * SIDE
        pad = size * [0.24, 0.13] + 6
        left, top = np.floor(pos - size / 2 - pad)
        right, bottom = np.ceil(pos + size / 2 + pad)
        assert left <= x < u <= right and top <= y < v <= bottom
        change[y:v, x:u] = False
        outside += int(change.sum())
        assert not change.any()
        pos = np.array(r["center"])
        half = np.array(r["size"]) * 0.5
        for variant, img in [("plain", plain), ("context", image)]:
            emit(
                variant + "-" + str(i),
                img,
                {
                    "photo": p["scene"]["photo"],
                    "group": p["scene"]["id"],
                    "target": name,
                    "box": (np.r_[pos - half, pos + half] * SIDE).tolist(),
                    "variant": variant,
                    "annotation": r["annotation"],
                    "seed": seed,
                    "support": trace[0] if variant == "context" else None,
                },
            )
    print(len(records), "renders", outside, "outside", flush=True)
    (ROOT / "records.json").write_text(json.dumps(records))


def judge():
    import torch
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )
    from torchvision.transforms.functional import to_tensor

    torch.set_num_threads(6)
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    names = weights.meta["categories"]
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights, min_size=SIDE, max_size=SIDE
    ).eval()
    rows = json.loads((ROOT / "records.json").read_text())
    with torch.inference_mode():
        for i in range(0, len(rows), 4):
            batch = rows[i : i + 4]
            images = []
            for r in batch:
                with Image.open(ROOT / (r["tag"] + ".png")) as img:
                    assert hashlib.sha256(img.tobytes()).hexdigest() == r["sha"]
                    images.append(to_tensor(img))
            for r, pred in zip(batch, model(images), strict=True):
                r["detections"] = [
                    [names[label], float(conf), box]
                    for label, conf, box in zip(
                        pred["labels"].tolist(),
                        pred["scores"].tolist(),
                        pred["boxes"].tolist(),
                        strict=True,
                    )
                    if conf >= 0.5
                ]
            if i % 20 == 0:
                print(i, len(rows), flush=True)
    Path("run/scene_readout.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if "--judge" in sys.argv:
        judge()
    else:
        draw()
