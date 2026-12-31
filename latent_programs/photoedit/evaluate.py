"""Evaluate automatic natural-photo edits, separating scope and color change."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from photoedit.model import MODES, PhotoEditor, prepare
from photoedit.photos import PHOTOS, ROOT, cases, mask
from regions.palette import PALETTE
from regions.photo import EditRefused, edit_photo


def measure(original, result, truth, target):
    difference = abs(result.astype(np.int16) - original).max(2)
    edited = difference >= 20
    inside = int((edited & truth).sum())
    outside = int((edited & ~truth).sum())
    swatch = np.array(PALETTE[target]) * 255 / 31

    def distance(rgb):
        return np.linalg.norm(rgb[truth & edited] - swatch, axis=1)

    closer = int((distance(original) - distance(result) >= 20).sum())
    area = int(truth.sum())
    return {
        "inside": inside,
        "outside": outside,
        "closer": closer,
        "foreground_changed": inside / area,
        "background_changed": outside / (truth.size - area),
        "improved": closer / area,
        "iou": inside / (area + outside),
        "any_outside": int(((difference > 0) & ~truth).sum()),
        "rgb_sha256": hashlib.sha256(result.tobytes()).hexdigest(),
    }


def summary(scores):
    return {
        **{
            k: float(np.mean([v[k] for v in scores]))
            for k in ("iou", "foreground_changed", "background_changed", "improved")
        },
        "zero_inside": sum(v["inside"] == 0 for v in scores),
        "majority_outside": sum(v["inside"] < v["outside"] for v in scores),
        "unchanged_at_threshold": sum(v["inside"] + v["outside"] == 0 for v in scores),
    }


def previous(rgb, query):
    text = f"Turn the {query['source']} region {query['target']}."
    try:
        out, _, trace = edit_photo(rgb, text)
        status = "edited"
    except EditRefused as exc:
        out, trace, status = rgb, {"reason": str(exc)}, "refused"
    return out, {"query": query, "command": text, "status": status, "proposal": trace}


def compare(rows, trial, control):
    delta = np.array(
        [r["scores"][trial]["iou"] - r["scores"][control]["iou"] for r in rows]
    )
    draws = np.random.default_rng(14).integers(len(delta), size=(8000, len(delta)))
    return {
        "control": control,
        "trial": trial,
        "mean_iou_delta": float(delta.mean()),
        "interval": np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "same_rgb": sum(
            r["scores"][trial]["rgb_sha256"] == r["scores"][control]["rgb_sha256"]
            for r in rows
        ),
    }


def run():
    model = PhotoEditor()
    rows = []
    digests = json.loads((ROOT / "digests.json").read_text())
    for im, ann, command in cases():
        photo = PHOTOS / im["file_name"]
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        assert digests[str(im["id"])] == digest
        with Image.open(photo) as image:
            source = prepare(image, model.book)
        record = {
            "photo": im["id"],
            "license": im["license"],
            "url": im["flickr_url"],
            "sha256": digest,
            "annotation": ann["id"],
            "command": command,
            "scores": {},
        }
        folder = ROOT / str(im["id"])
        folder.mkdir(exist_ok=True)
        draws = {method: model.edit(source, command, method) for method in MODES}
        draws["previous"] = previous(source.rgb, draws["global"][1]["query"])
        truth = mask(im, ann)
        for method, (out, trace) in draws.items():
            assert trace["query"] is not None
            record["scores"][method] = measure(
                source.rgb, out, truth, trace["query"]["target"]
            )
            record["scores"][method]["status"] = trace["status"]
            Image.fromarray(out).save(folder / (method + ".png"), compress_level=1)
            (folder / (method + ".json")).write_text(json.dumps(trace, indent=2) + "\n")
        rows.append(record)
    report = {k: summary([r["scores"][k] for r in rows]) for k in (*MODES, "previous")}
    contrasts = [
        compare(rows, a, b)
        for a, b in [
            ("silhouette", "component"),
            ("saliency", "global"),
            ("relative", "silhouette"),
        ]
    ]
    print(json.dumps(report, indent=2))
    Path("run/photoedit.json").write_text(
        json.dumps({"summary": report, "contrasts": contrasts, "cases": rows}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    run()
