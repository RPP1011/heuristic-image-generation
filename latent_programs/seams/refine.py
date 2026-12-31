"""Align local details across triples while preserving the weighted average pose."""

import hashlib
import json
from functools import lru_cache

import cv2
import numpy as np

from affinity.fit import fit, pool
from contours.fit import XY, average, register
from gestures.fixed import triples
from quality.fit import blur

from .fit import snapshot, view
from .landmarks import ROOT, light, locate

GRID = np.mgrid[4:192:8, 4:192:8][::-1].reshape(2, -1).T.copy()


def alignment(views):
    anchor = light(views[0])
    flow = [np.zeros_like(XY)]
    for other in views[1:]:
        targets = locate(anchor, light(other), GRID, GRID)
        shift = (targets - GRID).reshape(24, 24, 2).astype("f")
        # Local agreement tempers large, isolated matches.
        typical = cv2.medianBlur(shift, 3)
        estimate = 0.65 * shift + 0.35 * typical
        field = cv2.resize(estimate, (192, 192), interpolation=cv2.INTER_LINEAR)
        flow.append(blur(field, 3.0))
    mean = average(flow)
    residual = np.stack(flow) - mean
    longest = np.linalg.norm(residual, axis=-1).max(0)
    return residual * np.minimum(1, 9 / np.maximum(1, longest))[None, :, :, None]


def disagreement(views, mask):
    luma = np.stack([light(im) for im in views])
    high = luma - np.stack([blur(x, 2.4) for x in luma])
    chroma = views - luma[..., None]

    def deviation(val):
        return float(
            np.mean(
                [
                    abs(val[i, mask] - val[j, mask]).mean()
                    for i, j in [(0, 1), (0, 2), (1, 2)]
                ]
            )
        )

    return [deviation(high), deviation(chroma)]


def refine(group, info=None):
    views, signed, outside = register(group)
    shifts = alignment(views)
    coords = XY + shifts

    def warp(data):
        return np.stack(
            [
                cv2.remap(
                    im, field, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                for im, field in zip(data, coords, strict=True)
            ]
        )

    rgb = warp(views)
    if info is not None:
        mask = signed.min(0) > 0
        magnitude = np.linalg.norm(shifts, axis=3)
        info.update(
            magnitude=float(magnitude.mean()),
            maximum=float(magnitude.max()),
            sites=int(mask.sum()),
        )
        if mask.any():
            info.update(before=disagreement(views, mask), after=disagreement(rgb, mask))
    return rgb, warp(signed), outside


def match(item):
    cv2.setNumThreads(1)
    word, records = item
    mapping = dict(records)

    @lru_cache(maxsize=20)
    def get(uid):
        return view((uid, mapping[uid]))

    batches = []
    for m in triples()[word]:
        group = [
            (get(uid), flip)
            for uid, flip in zip(m["sources"], m["mirror"], strict=True)
        ]
        meta = {}
        result = pool(group, lambda group, meta=meta: refine(group, meta))
        result[3]["correspondence"] = meta
        assert all(result[3][field] == m[field] for field in ("sources", "mirror"))
        batches.append(result)
    return word, batches


def hashes():
    d = snapshot()
    for p in [ROOT / "weights.json", ROOT / "base.npz"]:
        d[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return d


if __name__ == "__main__":
    fit("fit", "base", ROOT, match)
    before = hashes()
    fit("lessons", "lessons", ROOT, match)
    assert before == hashes()
    (ROOT / "retention.json").write_text(
        json.dumps({"before": before, "after": hashes()}, indent=1) + "\n"
    )
