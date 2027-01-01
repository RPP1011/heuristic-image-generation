"""Audit unseen full frames after model selection. No subject or location at inference."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .encode import encode, export
from .evaluate import intersection
from .learn import box, load
from .recognize import frame, splits
from .sources import HERE, RUN, load_skill


def input_frame(uid):
    """Use the complete cached field of view and recreate padding at the skill resolution."""
    rgb, bounds = frame(uid)
    x, y, r, b = np.rint(np.array(bounds) * 160 / 256).astype(int)
    x1, y1, r1, b1 = np.rint(np.array(bounds) * 2).astype(int)
    ref = np.full((512, 512, 3), [241, 237, 222], np.uint8)
    ref[y1:b1, x1:r1] = cv2.resize(
        rgb[y:b, x:r], (r1 - x1, b1 - y1), interpolation=cv2.INTER_CUBIC
    )
    return ref, [v * 0.5 for v in (x1, y1, r1, b1)]


def generate(uid):
    ref, bounds = input_frame(uid)
    report = {"uid": uid, "sha256_512": hashlib.sha256(ref).hexdigest()}
    for method, folder in [("v1", RUN / "model"), ("v2", RUN / "v2/model")]:
        s, info = encode(*load(folder), ref, bounds)
        assert not info["label_supplied"]
        report[method] = {
            "subject": info["subject"],
            "box": box(s, info["subject"]).tolist(),
        }
        if method == "v2":
            export(RUN / "v2/audit" / str(uid), s, info, ref, load_skill())
    return report


def score(rows, labels, boxes):
    summary = {}
    for method in ["v1", "v2"]:
        correct = []
        by_class = {}
        for row in rows:
            uid = row["uid"]
            truth = labels[uid]
            row["truth"] = truth
            row["target_box"] = boxes[str(uid)]
            data = row[method]
            hit = truth == data["subject"]
            data["correct"] = hit
            by_class[truth] = by_class.get(truth, 0) + int(hit)
            data["iou"] = (
                intersection(np.array(data["box"]), np.array(boxes[str(uid)]))
                if hit
                else 0.0
            )
            if hit:
                correct.append(data["iou"])
        summary[method] = {
            "tested": len(rows),
            "correct": len(correct),
            "by_class": by_class,
            "conditional_iou": float(np.mean(correct)) if correct else None,
            "end_to_end_iou": float(sum(correct) / len(rows)),
            "correct_iou_50": sum(x >= 0.5 for x in correct),
        }
    return summary


def main():
    labels = {uid: name for name, items in splits()["audit"].items() for uid in items}
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(generate, labels))
    boxes = json.loads((HERE / "audit_boxes.json").read_text())
    assert set(map(int, boxes)) == set(labels)
    summary = score(rows, labels, boxes)
    print(json.dumps(summary, indent=2))
    (RUN / "v2/audit.json").write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
