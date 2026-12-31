"""Fit with agreement across distinct narration records, with equal mass per photo."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from contours.stage import CACHE as SPEECH
from contours.support import preview, trace
from contours.timing import events
from quality.data import CACHE as PHOTOS
from quality.data import targets

from .choices import COLUMNS, evidence
from .data import OUT


def agreement(candidates, other):
    """Symmetric area-normalized overlap with a separate narration's pointing."""
    _, h, w = candidates.shape
    xy, weights = trace(other, "fit")
    x, y = (xy * [w, h]).astype(int).T
    counts = np.zeros((h, w), "f")
    np.add.at(counts, (y, x), weights.astype("f"))
    radius = np.sqrt(weights @ ((xy - weights @ xy) ** 2).sum(1))
    sigma = min(h, w) * np.clip(0.052 + 0.56 * radius, 0.06, 0.21)
    field = cv2.GaussianBlur(counts, (0, 0), sigma)
    field /= field.max()
    return (
        2
        * np.sum(candidates * field, axis=(1, 2))
        / (candidates.sum((1, 2)) + field.sum())
    )


def observe(item):
    uid, rows, terms = item
    cv2.setNumThreads(1)
    observations = defaultdict(list)
    for row in rows:
        for ev in events([row], terms):
            observations[ev[0]].append(ev)
    rgb = preview(cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy())
    examples = []
    for group in observations.values():
        if len(group) < 2:
            continue
        for i, e in enumerate(group):
            candidates, x = evidence(rgb, e)
            y = np.mean(
                [
                    agreement(candidates, record)
                    for j, record in enumerate(group)
                    if j != i
                ],
                0,
            )
            joint = np.column_stack([x, y])
            joint -= joint.mean(0)
            examples.append(joint.T @ joint / len(joint))
    if examples:
        return uid, len(examples), np.mean(examples, 0)
    return uid, 0, None


def main():
    spec = targets()
    rows = orjson.loads((SPEECH / "fit.json").read_bytes())
    assert set(rows) == set(spec["train"])
    tasks = [(k, v, set(spec["words"])) for k, v in rows.items() if len(v) > 1]
    by_id = {}
    moments = []
    with ProcessPoolExecutor(max_workers=3) as workers:
        for uid, n, m in workers.map(observe, tasks):
            by_id[uid] = n
            if m is not None:
                moments.append(m)
    print(len(tasks), len(moments), sum(by_id.values()), flush=True)
    doc = {
        "columns": COLUMNS,
        "photos": len(moments),
        "moment": np.mean(moments, 0).round(9).tolist(),
    }
    (OUT / "fit-counts.json").write_text(json.dumps(by_id, indent=1) + "\n")
    (OUT / "moments.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
