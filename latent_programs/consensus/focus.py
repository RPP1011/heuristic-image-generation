"""Rank sources using the complete narration without reading evaluation masks."""

import re
from pathlib import Path

import numpy as np
import orjson

from contours.timing import events
from contrastive.scale.data import ROOT as ARCHIVE
from discovery.review import SET

from .data import PANELS, ROOT

METHODS = ["generic", "isolated", "size", "language", "shifted", "attention"]


def topicality(rows, w):
    values = []
    for tokens, _ in rows:
        names = [s for t, _, _ in tokens for s in re.findall("[a-z]{2,}", t)]
        if w in names:
            share = names.count(w) / len(names)
            values.append(
                1.2 * np.exp(-names.index(w) / 10) + 1.6 * np.log1p(30 * share)
            )
    assert values
    return float(np.mean(values))


def evidence(field, event, words):
    x, y = (event[-1][:, 1:3] * 32).astype(int).clip(0, 31).T
    area = field.mean()
    extra = [
        field[(y + offset) % 32, (x + offset) % 32].mean() - area for offset in [16, 0]
    ]
    return np.array([area, words, *extra])


def scores(original, c):
    generic, _, _, isolated = original
    area, language, shifted, attention = c
    return [
        generic,
        isolated,
        isolated + 2 * np.sqrt(area),
        isolated + language,
        isolated + language + 2.5 * shifted,
        isolated + language + 2.5 * attention,
    ]


def run(panel):
    speech = orjson.loads(Path("cache", panel, "test.json").read_bytes())
    with (
        np.load(ROOT / (panel + ".npz")) as f,
        np.load(ARCHIVE / (panel + ".npz")) as a,
    ):
        np.testing.assert_array_equal(f["ids"], a["ids"])
        np.testing.assert_array_equal(f["words"], a["names"])
        fields = np.unpackbits(a["fields"][:, 0], axis=-1).astype(bool)
        keys = []
        cues = []
        ranks = []
        for uid, w, base, mask in zip(
            f["ids"], f["words"], f["scores"], fields, strict=True
        ):
            if w not in SET["words"]:
                continue
            rows = speech[uid]
            (ev,) = events(rows, {w})
            c = evidence(mask, ev, topicality(rows, w))
            keys.append((uid, w))
            cues.append(c)
            ranks.append(scores(base, c))
    assert len(set(keys)) == len(keys)
    np.savez_compressed(
        ROOT / (panel + "-focus.npz"),
        keys=keys,
        cues=cues,
        ranks=ranks,
        methods=METHODS,
    )
    print(panel, len(keys), flush=True)


if __name__ == "__main__":
    for name in PANELS:
        run(name)
