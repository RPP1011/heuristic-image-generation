"""Factor the two material predictions into the exact terms of consensus.fusion."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from affinity.edits import png
from affinity.fit import regions
from affinity.generate import subject
from claims import generate
from claims.fit import encode, observe
from consensus.fusion import Q, fuse, mix, registered, silhouette
from contours.fit import average
from contours.generate import draw
from discovery.geometry import decode
from pigments.generate import apply
from quality.fit import blur

from .probe import footprints
from .scene import PARENTS, ROOT, SEED, uncolored
from .support import CASES
from .trace import iou

SWITCHES = ["opacity", "low", "mid", "fine", "grouping_and_variation"]


def bands(rgb):
    result, q = fuse(rgb)
    previous = np.stack([blur(v, 8.0) for v in rgb])
    parts = [mix(previous, q[0] / np.float32(Q))]
    for k, (current, radius) in enumerate(
        [(np.stack([blur(v, 1.8) for v in rgb]), 4.0), (rgb, 1.2)], 1
    ):
        weights = q[k] / np.float32(Q)
        detail = current - previous
        power = np.stack([blur(v, radius) for v in detail.mean(3) ** 2])
        texture = mix(detail, weights)
        energy = (power * weights).sum(0)
        gain = np.sqrt((energy + 20) / (blur(texture.mean(2) ** 2, radius) + 20)).clip(
            0.94, 1.35
        )
        parts.append(texture * gain[..., None])
        previous = current
    np.testing.assert_array_equal((parts[0] + parts[1] + parts[2]).clip(0, 255), result)
    return parts, q


def load(word, code):
    return json.loads(
        (ROOT / "states" / (word + "-order-" + code + ".json")).read_bytes()
    )


def study(word):
    cv2.setNumThreads(1)
    rec = json.loads((ROOT / "anchor.json").read_bytes())[word]
    g = [
        (observe((uid, (word, 0))), flip)
        for uid, flip in zip(rec["sources"], rec["mirror"], strict=True)
    ]
    rgb, sdf, _ = registered(g)
    colors = [rgb, np.roll(rgb, -2, 0)]
    supports = [silhouette(sdf), silhouette(np.roll(sdf, -2, 0))]
    images, coefficients = zip(*[bands(x) for x in colors], strict=True)
    noise = [np.sqrt(average((x - average(x)) ** 2).mean(2)) for x in colors]
    membership = {
        (a, b): regions(colors[b], supports[a]) for a, b in product([0, 1], repeat=2)
    }
    base = uncolored(word, SEED)
    modes = generate.vocabulary()[word]
    initial, goal = load(word, "00"), load(word, "02")
    areas = [footprints(z)[1] for z in [initial, goal]]
    take = areas[0] | areas[1]
    target = decode(goal).astype("i2")
    grid = [quantize_mask(a) for a in supports]
    values = [coefficients[0], np.roll(coefficients[1], 2, axis=1)]
    weights = np.stack(
        [
            q[:, :, (grid[0] | grid[1]).repeat(4, 0).repeat(4, 1)].mean(-1) / Q
            for q in values
        ]
    )
    rows = {}
    with ZipFile(ROOT / (word + "-bands.zip"), "w", compression=ZIP_DEFLATED) as f:
        for bits in product([0, 1], repeat=5):
            a, b, c, d, e = bits
            code = "".join(map(str, bits))
            image = (images[b][0] + images[c][1] + images[d][2]).clip(0, 255)
            state = encode(image, supports[a], noise[e])
            rng = np.random.default_rng(SEED)
            _, local = draw(word, SEED, 1, modes)
            group, _, _ = subject(
                (state, None, membership[a, e]),
                local,
                True,
                rng.uniform(0.95, 1.06),
                rng.normal(0, 0.43, 3),
            )
            group.update({key: base["groups"][2][key] for key in PARENTS})
            # Always reuse the unmodified upper occurrence after its normal paint pass.
            z = {**initial, "groups": [*initial["groups"][:2], group]}
            apply({"groups": [None, group]}, [(word, "blue")])
            if code == "00000":
                assert z == initial
            if code == "11111":
                assert z == goal
            pix = decode(z)
            rows[code] = {
                "mae": float(abs(pix - target)[take].mean()),
                "overlap": iou(grid[a], grid[1]),
            }
            f.writestr(code + ".png", png(pix))
            f.writestr(code + ".json", json.dumps(z, separators=(",", ":")) + "\n")
    print(word, {k: round(v["mae"], 1) for k, v in rows.items()}, flush=True)
    return word, {"rows": rows, "mean_weights": weights.tolist()}


def quantize_mask(a):
    return np.rint(a.reshape(48, 4, 48, 4).mean((1, 3)) * 31) >= 16


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        result = {"switches": SWITCHES, "examples": dict(pool.map(study, CASES))}
    (ROOT / "bands.json").write_text(json.dumps(result, indent=1) + "\n")
