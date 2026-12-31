"""Measure resemblance of rendered subject pixels to all three contributing views."""

import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from discovery.geometry import matrix
from discovery.hidden import interval
from discovery.review import tasks

from .episodes import episodes
from .fit import XY, register, view
from .generate import ROOT, draw, plan, vocabulary


def check(item, phase, root, lexicon, planner, observe, registration=register):
    cv2.setNumThreads(1)
    word, observations, cases = item
    modes = lexicon()[word]
    audit = json.loads((root / (phase + "-sources.json")).read_text())[word]
    inputs = {uid: (uid, event) for uid, event in observations}
    sources = {}
    registered = {}
    rows = {}
    with ZipFile(root / "images.zip") as arc:
        for key, i, terms, seed in cases:
            idx, _ = draw(word, seed, terms[: 2 * i : 2].count(word), modes)
            if idx not in registered:
                group = []
                m = audit[idx]
                for uid, flip in zip(m["sources"], m["mirror"], strict=True):
                    if uid not in sources:
                        sources[uid] = observe(inputs[uid])
                    group.append((sources[uid], flip))
                aligned = registration(group)[0]
                unaligned = np.stack(
                    [
                        sample.rgb[:, ::-1] if flip else sample.rgb
                        for sample, flip in group
                    ]
                )
                registered[idx] = (unaligned, aligned)
            subject = planner(" ".join(terms), seed)["groups"][1 + i]
            state = modes[idx][0]
            pixels = np.argwhere(state[..., 7] >= 16)
            center = 2 * (pixels.min(0) + pixels.max(0) + 1)[::-1]
            inside = (state[..., 7] >= 16).repeat(4, axis=0).repeat(4, axis=1)
            transform = matrix(subject)
            xy = (
                (XY + 0.5 - center) @ transform[:2, :2].T + transform[:2, 2] - 0.5
            ).astype("f")
            inside &= ((xy >= 0) & (xy <= 255)).all(-1)
            rgb = np.array(Image.open(io.BytesIO(arc.read(key + ".png"))))
            decoded = cv2.remap(rgb, xy, None, cv2.INTER_LINEAR).astype(float)
            errors = [
                abs(v[:, inside] - decoded[inside]).mean((1, 2)).round(3).tolist()
                for v in registered[idx]
            ]
            rows[f"{key}/{i}"] = {"word": word, "mode": idx, "mae": errors}
    return rows


def run(
    root=ROOT, lexicon=vocabulary, planner=plan, observe=view, registration=register
):
    members = defaultdict(list)
    for key, (kind, terms, seed) in tasks().items():
        for i, word in enumerate(terms[::2]):
            members[word].append((key, i, terms, seed))
    rows = {}
    for phase, name in [("fit", "base"), ("lessons", "lessons")]:
        data = episodes(phase)
        items = [(w, records, members[w]) for w, records in sorted(data.items())]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for part in pool.map(
                partial(
                    check,
                    phase=name,
                    root=root,
                    lexicon=lexicon,
                    planner=planner,
                    observe=observe,
                    registration=registration,
                ),
                items,
            ):
                rows.update(part)
        print(name, len(rows), flush=True)
    assert len(rows) == 720
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["word"]].append(np.min(row["mae"], axis=1))
    errors = np.array([np.mean(v, axis=0) for v in groups.values()])
    report = {
        "columns": ["canonical", "registered"],
        "closest_mean_by_word": interval(errors),
        "minimum": np.min([x["mae"] for x in rows.values()], axis=(0, 2)).tolist(),
        "subjects": rows,
    }
    (root / "resemblance.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report["closest_mean_by_word"], report["minimum"])


if __name__ == "__main__":
    run()
