"""Score predictions for withheld RGB frames after sealing all 128 cases."""

import json
from collections import defaultdict
from zipfile import ZipFile

import numpy as np
from PIL import Image

from discovery.hidden import interval

from .data import ROOT
from .video import NAMES, read, trials


def metrics(image, target):
    def field(x):
        gray = x.astype("d").mean(2)
        return np.stack(np.gradient(gray)).ravel()

    a, b = map(field, (image, target))
    return [
        float(abs(image.astype("d") - target).mean()),
        float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8)),
    ]


def report(rows):
    by = defaultdict(list)
    for key, values in rows.items():
        by[key.rsplit("-", 1)[0]].append(values)
    assert len(by) == 32 and all(len(v) == 4 for v in by.values())
    x = np.stack([np.mean(v, 0) for v in by.values()])
    diffs = interval(x[:, [-1]] - x[:, :-1])
    return {
        "fields": ["mae", "signed_gradient_cosine"],
        "clips": len(by),
        "means": dict(zip(NAMES, interval(x), strict=True)),
        "delta": dict(zip(NAMES[:-1], diffs, strict=True)),
        "passed": all(s[0][2] < 0 and s[1][1] > 0 for s in diffs),
    }


def run():
    rows = {}
    jobs = json.loads((ROOT / "video-inputs.json").read_bytes())
    assert jobs == [list(r) for r in trials()]
    with ZipFile(ROOT / "video.zip") as arc:
        for key, _, path in jobs:
            target = read(path)
            rows[key] = [
                metrics(np.array(Image.open(arc.open(f"{key}-{name}.png"))), target)
                for name in NAMES
            ]
    out = report(rows)
    (ROOT / "video-rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    (ROOT / "video-results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    run()
