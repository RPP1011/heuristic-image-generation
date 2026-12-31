"""Map every solid cell forward through its actual homography to audit source resemblance."""

import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from contours.fit import XY
from contours.generate import draw
from discovery.geometry import matrix
from discovery.hidden import interval
from discovery.review import tasks
from recurrence.fit import view
from transport.register import warp

from . import fixed, generate
from .data import FIXED, ROOT
from .mesh import VERTICES, Q, evaluate, faces, lattice


def positions(sites, offsets):
    a, b, c, d = faces(VERTICES + offsets / 25, sites).transpose(1, 0, 2)
    # Projective map of [0,1]^2 to the learned corners in perimeter order.
    m = np.stack([b - c, d - c], axis=2)
    g, h = np.linalg.solve(m, (a - b + c - d)[..., None])[..., 0].T[:, :, None, None]
    u, v = ((XY[:4, :4].reshape(1, 16, 2) + 0.5) / 4).transpose(2, 0, 1)[..., None]
    return (
        a[:, None] * (1 - u - v) + b[:, None] * (1 + g) * u + d[:, None] * (1 + h) * v
    ) / (1 + u * g + v * h)


def check(item):
    cv2.setNumThreads(1)
    w, info, cases = item
    modes = fixed.vocabulary()[w]
    sources, registered = {}, {}
    result = []
    with ZipFile(FIXED / "images.zip") as first, ZipFile(ROOT / "images.zip") as second:
        for key, i, terms, seed in cases:
            k = terms[: 2 * i : 2].count(w)
            idx, _ = draw(w, seed, k, modes)
            nodes = generate.fields()[w][idx]
            if idx not in registered:
                m = info[idx]
                raw = []
                for uid, flip in zip(m["sources"], m["mirror"], strict=True):
                    if uid not in sources:
                        sources[uid] = view((uid, (w, 0.0))).rgb
                    raw.append(sources[uid][:, :: -1 if flip else 1])
                aligned = np.stack(
                    [
                        warp(im.astype("f"), XY + evaluate(n / Q, XY + 0.5).astype("f"))
                        for im, n in zip(raw, nodes, strict=True)
                    ]
                )
                sites = np.argwhere(modes[idx][0][..., 7] >= 16)
                y, x = sites.T
                data = [
                    a.reshape(3, 48, 4, 48, 4, 3)
                    .transpose(0, 1, 3, 2, 4, 5)[:, y, x]
                    .reshape(3, len(sites), 16, 3)
                    for a in (np.stack(raw), aligned)
                ]
                registered[idx] = (sites, data)
            sites, data = registered[idx]
            center = 2 * (sites.min(0) + sites.max(0) + 1)[::-1]
            g = fixed.plan(" ".join(terms), seed)["groups"][1 + i]
            transform = matrix(g)
            bent = lattice(nodes, generate.DRAWS[generate.index(w, seed, k)])
            trial = []
            for offset, arc in [(0, first), (bent, second)]:
                xy = (
                    (positions(sites, offset) - center) @ transform[:2, :2].T
                    + transform[:2, 2]
                    - 0.5
                ).astype("f")
                inside = ((xy >= 0) & (xy <= 255)).all(-1)
                rgb = np.array(Image.open(io.BytesIO(arc.read(key + ".png"))))
                decoded = cv2.remap(rgb, xy, None, cv2.INTER_LINEAR).astype(float)
                errors = [
                    abs(v[:, inside] - decoded[inside]).mean((1, 2)).round(3).tolist()
                    for v in data
                ]
                trial.append({"word": w, "mode": idx, "mae": errors})
            result.append((f"{key}/{i}", trial))
    return result


def run():
    members = defaultdict(list)
    for key, (_, terms, seed) in tasks().items():
        for i, w in enumerate(terms[::2]):
            members[w].append((key, i, terms, seed))
    info = {}
    for phase in ("base", "lessons"):
        info.update(json.loads((FIXED / (phase + "-sources.json")).read_bytes()))
    jobs = [(w, info[w], cases) for w, cases in members.items()]
    rows = [{}, {}]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(check, jobs):
            for key, trial in result:
                for table, item in zip(rows, trial, strict=True):
                    table[key] = item
    for folder, table in zip([FIXED, ROOT], rows, strict=True):
        assert len(table) == 720
        d = defaultdict(list)
        for item in table.values():
            d[item["word"]].append(np.min(item["mae"], axis=1))
        report = {
            "columns": ["canonical", "registered"],
            "closest_mean_by_word": interval(
                np.stack([np.mean(v, 0) for v in d.values()])
            ),
            "minimum": np.min([r["mae"] for r in table.values()], axis=(0, 2)).tolist(),
            "subjects": table,
        }
        (folder / "resemblance.json").write_text(json.dumps(report, indent=1) + "\n")
        print(folder, report["closest_mean_by_word"], report["minimum"], flush=True)


if __name__ == "__main__":
    run()
