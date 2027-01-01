"""Diagnostic on the already inspected ADE development images. No fitting."""

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from dense_parts.pilot import CACHE, OFFSETS, load
from shared_vocab.region_primitives import boxes


def count(matrix):
    if not matrix.size:
        return 0
    return int(
        np.sum(
            maximum_bipartite_matching(csr_matrix(matrix >= 0.5), perm_type="column")
            >= 0
        )
    )


def evaluate(im, w, h, rows):
    H, W = im.shape
    q = boxes(im)
    x, y, r, b = q.T
    area = (r - x) * (b - y)
    mat = []
    sizes = []
    bounds = []
    for _, _, parent, u, v in rows:
        if parent is not None:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.column_stack([u, v]).astype("i4")], 1)
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST_EXACT)
        if not m.any():
            sizes.append(0)
            bounds.append([False] * 3)
            mat.append(np.zeros(len(q)))
            continue
        a = cv2.integral(m)
        i = a[b, r] - a[b, x] - a[y, r] + a[y, x]
        s = int(m.sum())
        mat.append(i / (area + s - i))
        sizes.append(s)
        hits = []
        for k in (4, 8, 16):
            # Best union at IoU .5 includes cells where intersection - .5 * extra area > 0.
            fg = np.add.reduceat(
                np.add.reduceat(m, np.arange(0, H, k), 0), np.arange(0, W, k), 1
            ).astype(float)
            total = np.outer(np.diff(np.r_[0:H:k, H]), np.diff(np.r_[0:W:k, W]))
            hits.append(np.maximum(0, fg - 0.5 * (total - fg)).sum() >= 0.5 * s)
        bounds.append(hits)
    mat = np.array(mat)
    ok = np.array(sizes) >= 64
    return np.array(
        [
            len(q),
            len(mat),
            sum(np.array(sizes) == 0),
            count(mat),
            ok.sum(),
            count(mat[ok]),
            *np.sum(bounds, axis=0),
        ]
    )


if __name__ == "__main__":
    scores = []
    for key in OFFSETS[4::5]:
        for uid, w, h, rows in load(key):
            im = cv2.imread(str(CACHE / (uid + ".png")), 0)
            scores.append(evaluate(im, w, h, rows))
    names = [
        "boxes",
        "roots",
        "vanished",
        "matched",
        "roots_ge64",
        "matched_ge64",
        "oracle4",
        "oracle8",
        "oracle16",
    ]
    print(dict(zip(names, np.sum(scores, axis=0).tolist(), strict=True)))
