"""Diagnostic only. Probe the original 80 training anchors, never the photo test set."""

import json

import cv2
import numpy as np

from partfirst.photos.data import OUT, SIZE, WORDS, held, localize, photos

from .primitive import DEST
from .transfer import held_tiles


def gallery():
    cv2.setNumThreads(1)
    programs = json.loads((OUT / "programs.json").read_bytes())["programs"]
    anchors = {word: programs[word]["anchor"] for word in WORDS}
    assert not any(held(uid) for uid in anchors.values())
    rows = {}
    for uid, word, image, weak in photos(False):
        if uid != anchors[word]:
            continue
        rgb, mask = localize(image, weak)
        y, x = np.nonzero(mask)
        xy = np.column_stack([x, y]) + 0.5 - SIZE / 2
        scores, _ = held_tiles(xy, rgb[y, x].mean(1), 1)
        rows[word] = {"id": uid, **scores}
    assert set(rows) == set(WORDS)
    return {word: rows[word] for word in WORDS}


if __name__ == "__main__":
    result = gallery()
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / "gallery.json").write_text(json.dumps(result, indent=2) + "\n")
    for key in ["plane", "stripes", "half_shift", "local", "local_stripes"]:
        print(key, np.mean([r[key] for r in result.values()]))
    for key, control in [("stripes", "plane"), ("local_stripes", "local")]:
        print(
            key,
            "beats",
            control,
            sum(r[key] < r[control] for r in result.values()),
            "of",
            len(result),
        )
