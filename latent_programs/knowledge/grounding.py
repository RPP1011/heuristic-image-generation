"""Independent ground-truth test. Only this reader opens COCO instance masks."""

import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import orjson
from PIL import Image, ImageDraw
from scipy.stats import rankdata

from codec import heldout
from program import tokens

from .fetch import ROOT, digest
from .model import Knowledge
from .render import decoder, evidence, visual_codes
from .study import OUT, SEED, interval, mean_by_type


def masks(ids, split="train", *, category_names=None):
    if split not in ("train", "val"):
        raise ValueError("unknown COCO split")
    path = ROOT / "annotations.zip"
    if (
        digest(path)
        != "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
    ):
        raise ValueError("COCO archive mismatch")
    with ZipFile(path) as archive:
        d = orjson.loads(archive.read(f"annotations/instances_{split}2017.json"))
    names = {r["id"]: r["name"] for r in d["categories"]}
    if category_names is not None:
        category_names.update(names.values())
    sizes = {r["id"]: [r["width"], r["height"]] for r in d["images"] if r["id"] in ids}
    targets = defaultdict(lambda: Image.new("1", (128, 128)))
    for row in d["annotations"]:
        i = row["image_id"]
        if i in sizes and not row["iscrowd"]:
            draw = ImageDraw.Draw(targets[i, names[row["category_id"]]])
            for p in row["segmentation"]:
                xy = np.asarray(p).reshape(-1, 2) * 128 / sizes[i]
                draw.polygon(xy.ravel().tolist(), fill=1)
    for (i, name), im in sorted(targets.items()):
        mask = np.asarray(im).reshape(32, 4, 32, 4).sum((1, 3)) >= 8
        if 4 <= mask.sum() <= 1020:
            yield i, name, mask


def auc(heat, mask):
    ranks = rankdata(heat).reshape(mask.shape)
    n = int(mask.sum())
    return float((ranks[mask].sum() - n * (n + 1) / 2) / (n * (mask.size - n)))


def main():
    model = Knowledge.load(OUT / "memory.npz")
    # Additional frozen controls. The existing heatmap had much more training
    # data. Score missing names at chance instead of dropping any questions.
    baseline = Path("run/ground.npz")
    with np.load(baseline) as stored:
        known = set(stored["names"])

    @cache
    def word_only(field, name):
        return sum(
            np.log2(model.hypothesize(field, w)["word"] / model.priors[field])
            for w in tokens(name)
        )

    manifest = json.loads((OUT / "manifest.json").read_text())["files"]
    grids = {}
    for name, sha in manifest.items():
        if name.startswith("shard"):
            with np.load(ROOT / ("coco" + name[5:] + ".npz")) as d:
                if str(d["sha"]) != sha:
                    raise ValueError("wrong inputs")
                grids.update(
                    {int(i): g for i, g in zip(d["ids"], d["grids"]) if heldout(i)}
                )
    assert model.sources.isdisjoint(f"coco/{i}" for i in grids)
    cases = list(masks(grids))
    ids, words, _labels = zip(*cases)
    names, idx = np.unique(words, return_inverse=True)
    rng = np.random.default_rng(SEED)
    other = rng.permutation(words)
    donor = dict(zip(sorted(grids), np.roll(sorted(grids), 1)))
    scores = []
    for (i, w, m), alternative in zip(cases, other):
        g = grids[i]
        parts = evidence(model, w, g)
        full = sum(parts.values())
        mixed = np.where(m[:, :, None], g, grids[donor[i]])
        options = {
            "program": full,
            "word_only": sum(
                word_only(field, w)[code] for field, code in visual_codes(g).items()
            ),
            "existing": decoder().ground(g, w)
            if known.intersection(tokens(w))
            else np.zeros_like(full),
            "position": parts["place"],
            "appearance": parts["color"] + parts["detail"],
            "shuffle": sum(evidence(model, str(alternative), g).values()),
            "permuted": rng.permutation(full.ravel()).reshape(m.shape),
            "background": sum(evidence(model, w, mixed).values()),
        }
        scores.append({k: auc(v, m) for k, v in options.items()})
    table = {k: np.array([s[k] for s in scores]) for k in scores[0]}
    report = {
        "existing_sha256": digest(baseline),
        "existing_unknown": [
            name for name in names if not known.intersection(tokens(name))
        ],
        "categories": len(names),
        "images": len(set(ids)),
        "questions": len(scores),
        "auc": {k: float(mean_by_type(v, idx)) for k, v in table.items()},
        "paired": {
            k: interval(table["program"] - v, np.array(ids), idx)
            for k, v in table.items()
            if k != "program"
        },
    }
    print(report, flush=True)
    report["by_name"] = {
        name: dict(
            n=int((idx == j).sum()),
            **{k: float(v[idx == j].mean()) for k, v in table.items()},
        )
        for j, name in enumerate(names)
    }
    report["cases"] = [
        dict(image=i, name=w, **s) for (i, w, _), s in zip(cases, scores)
    ]
    (OUT / "grounding.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
