"""Does a proposed cut track a real change of material? No image reader or label."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from claims.data import PANELS
from claims.data import ROOT as PREVIOUS
from claims.propose import proposal, removed
from consensus.data import ROOT as EARLIER
from recurrence.propose import read

from .data import METHODS, ROOT

FIELDS = [
    "area",
    "rim",
    "dominant",
    "compact",
    "frame_clear",
    "size_agreement",
    "shifted",
    "aligned",
]


def edge_samples(valid):
    # Find actual transitions halfway between foreground and background.
    # Obtain less noisy normals from a smoothed field. Handle thin regions.
    f = cv2.GaussianBlur(valid.astype("f"), (7, 7), 1.25)
    grad = np.stack(
        [cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1)], axis=2
    )
    output = []
    for axis in (0, 1):
        jumps = np.diff(valid.astype("i1"), axis=axis)
        y, x = np.nonzero(jumps)
        unit = np.eye(2, dtype="f")[1 - axis]
        offset = unit.astype(int)
        normal = grad[y, x] + grad[y + offset[1], x + offset[0]]
        normal += jumps[y, x, None] * unit * 0.75
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
        xy = np.stack([x, y], axis=1).astype("f") + 0.5 * unit
        output.append(np.column_stack([xy, normal]))
    return np.vstack(output)


def strength(lab, samples, radius):
    if not len(samples):
        return 0.0
    xy, normal = samples[:, :2], samples[:, 2:]

    def jump(width):
        offsets = np.array([-2.1, -1, 1, 2.1], "f") * np.float32(width)
        grid = xy[None, :, :] + normal[None, :, :] * offsets[:, None, None]
        abcd = cv2.remap(
            lab, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        left, cross, right = np.linalg.norm(np.diff(abcd, axis=0), axis=2)
        # A broad transition with no defined boundary is weaker than an isolated step.
        return cross / (cross + 14 + 0.8 * (left + right))

    response = 0.55 * jump(max(1.2, radius * 0.07)) + 0.45 * jump(
        max(2.3, radius * 0.17)
    )
    # The lower quarter carries its own mass, so a few sharp corners cannot dominate.
    return float(0.65 * response.mean() + 0.35 * np.quantile(response, 0.25))


def measure(rgb, mask, span):
    h, w = rgb.shape[:2]
    valid = cv2.resize(mask.astype("u1"), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    n = int(valid.sum())
    if not n:
        return np.zeros(len(FIELDS))
    radius = np.sqrt(n / np.pi)
    frame = int(valid[[0, -1]].sum() + valid[:, [0, -1]].sum())
    edges = edge_samples(valid)
    perimeter = len(edges) + frame
    size = np.sqrt(n / (h * w))
    compact = min(1.0, 2 * np.sqrt(np.pi * n) / perimeter)
    dominant = (
        cv2.connectedComponentsWithStats(valid)[2][1:, cv2.CC_STAT_AREA].max() / n
    )
    clear = not frame
    fit = np.exp(
        -abs(np.log((span + 1.25) / (0.58 * size * 32 / np.sqrt(np.pi) + 1.25)))
    )
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f")
    lab[..., 1:] *= 1.35
    shifted = np.roll(lab, (h // 2, w // 2), axis=(0, 1))
    return np.array(
        [
            size**2,
            frame / perimeter,
            dominant,
            compact,
            clear,
            fit,
            strength(shifted, edges, radius),
            strength(lab, edges, radius),
        ]
    )


def increments(v):
    area, rim, dominant, compact, clear, agreement, shifted, aligned = v
    if not area:
        return np.array([0, -10, -10, -10])
    # Mild area preference up to 35% of a frame. Keep the same non-RGB cues.
    shape = (
        0.57 * np.log(min(area, 0.35) + 0.015)
        - 3.2 * rim
        + 0.38 * clear
        + 1.8 * dominant
        + 0.64 * compact
        + 1.2 * agreement
    )
    return np.array([0, shape, shape + 8 * shifted, shape + 8 * aligned])


def example(item):
    cv2.setNumThreads(1)
    split, uid, w, mask, span = item
    if split == "sources":
        rgb = read(uid, True)
        mask = proposal(uid, w) >= 0.5
    else:
        rgb = cv2.imread(str(Path("cache", split, uid + ".png")))[:, :, ::-1].copy()
    return measure(rgb, mask, span)


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    removed()
    with ProcessPoolExecutor(3) as pool:
        for split in ("sources", *PANELS):
            with (
                np.load(PREVIOUS / (split + ".npz")) as c,
                np.load(EARLIER / (split + ".npz")) as b,
            ):
                ids, words = c["ids"], c["words"]
                for key in ("ids", "words"):
                    np.testing.assert_array_equal(c[key], b[key])
                masks = np.unpackbits(c["masks"][:, 1], axis=-1).astype(bool)
                original = b["scores"][:, -1] + c["cues"][:, 0]
                items = [
                    (split, *row)
                    for row in zip(
                        ids.tolist(),
                        words.tolist(),
                        masks,
                        b["cues"][:, 2],
                        strict=True,
                    )
                ]
                features = np.stack(list(pool.map(example, items, chunksize=12)))
            delta = np.stack([increments(v) for v in features])
            assert np.isfinite(delta).all()
            np.savez_compressed(
                ROOT / (split + ".npz"),
                words=words,
                ids=ids,
                values=features,
                fields=FIELDS,
                delta=delta,
                scores=delta + original[:, None],
                methods=METHODS,
            )
            print(split, len(ids), features.mean(0).round(3), flush=True)


if __name__ == "__main__":
    run()
