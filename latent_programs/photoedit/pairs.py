"""Counterfactual noun swaps on composite development photographs."""

import json
import zipfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from photoedit.evaluate import measure
from photoedit.language import parse
from photoedit.model import PhotoEditor, prepare
from photoedit.photos import PHOTOS, ZIP, cases, mask

METHODS = ("silhouette", "relative")


def paired(classes):
    with zipfile.ZipFile(ZIP) as z:
        data = json.loads(z.read("annotations/instances_val2017.json"))
    labels = defaultdict(set)
    for a in data["annotations"]:
        labels[a["image_id"]].add(a["category_id"])
    rows = []
    for im, ann, command in cases():
        query = parse(command, classes)
        with Image.open(PHOTOS / im["file_name"]) as pic:
            image = pic.convert("RGB")
            image.thumbnail((240, 240), Image.Resampling.LANCZOS)
        truth = Image.fromarray(mask(im, ann)).resize(
            image.size, Image.Resampling.NEAREST
        )
        rows.append((im["id"], ann["category_id"], command, query, image, truth))
    for left, right in combinations(rows, 2):
        if left[3]["source"] != right[3]["source"]:
            continue
        if left[1] in labels[right[0]] or right[1] in labels[left[0]]:
            continue
        photo = Image.new("RGB", (512, 256), (155, 155, 155))
        targets = []
        for i, (key, _, command, query, image, truth) in enumerate([left, right]):
            offset = (i * 256 + 128 - image.width // 2, 128 - image.height // 2)
            photo.paste(image, offset)
            gate = Image.new("1", photo.size)
            gate.paste(truth, offset)
            targets.append((key, command, query["target"], np.asarray(gate)))
        yield photo, targets


def assess_pair(src, targets, editor, method):
    results = []
    for _, command, target, truth in targets:
        out, _ = editor.edit(src, command, method)
        s = measure(src.rgb, out, truth, target)
        results.append((s["inside"], s["outside"], s["closer"], s["rgb_sha256"]))
    # Require most of the change to be in the requested mask AND
    # >=10% of that mask to move substantially closer to the target.
    success = all(
        r[0] > r[1] and r[2] >= 0.10 * t[-1].sum() for r, t in zip(results, targets)
    )
    return {
        "changed": results[0][3] != results[1][3],
        "both": bool(success),
        "counts": [[int(t[-1].sum()), *r[:3]] for r, t in zip(results, targets)],
    }


if __name__ == "__main__":
    editor = PhotoEditor()
    rows = []
    for photo, targets in paired(editor.classes):
        src = prepare(photo, editor.book)
        row = {"photos": [t[0] for t in targets]}
        for method in METHODS:
            row[method] = assess_pair(src, targets, editor, method)
        rows.append(row)
    report = {
        m: {k: sum(r[m][k] for r in rows) for k in ("changed", "both")} for m in METHODS
    }
    print(len(rows), report)
    Path("run/photoedit_pairs.json").write_text(
        json.dumps({"summary": report, "rows": rows}, separators=(",", ":")) + "\n"
    )
