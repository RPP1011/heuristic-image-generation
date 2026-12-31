"""Compare the actual frozen maps with each full generated image and the scores."""

import json
from base64 import b64encode
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from discovery.review import SET, tasks
from recurrence.data import ROOT as PREVIOUS

from .data import CACHE, ROOT, SHAPE
from .predict import METHODS


def payload():
    cv2.setNumThreads(1)
    lookup = {(t[0], s): k for k, (kind, t, s) in tasks().items() if kind != "pair"}
    order = SET["words"] + list(SET["lessons"])
    with np.load(ROOT / "predictions.npz") as f:
        assert f["methods"].tolist() == METHODS
        maps = dict(zip(f["words"], f["forecasts"], strict=True))
    tests = [
        json.loads((ROOT / (name + ".json")).read_bytes())["all"]["terms"]
        for name in ("scores", "lvis")
    ]
    result = []
    with ExitStack() as stack:
        files = [
            stack.enter_context(ZipFile(folder / "images.zip"))
            for folder in [PREVIOUS, SHAPE, ROOT]
        ]
        for word in order:
            ids = [lookup[word, s] for s in SET["seeds"]]

            def jpg(arc, key):
                im = cv2.imdecode(
                    np.frombuffer(arc.read(key + ".png"), np.uint8), cv2.IMREAD_COLOR
                )
                assert im.shape == (256, 256, 3)
                return b64encode(
                    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
                ).decode()

            result.append(
                {
                    "word": word,
                    "ids": ids,
                    "images": [[jpg(arc, key) for key in ids] for arc in files],
                    "maps": b64encode(maps[word].astype("<u2").tobytes()).decode(),
                    "scores": [test.get(word) for test in tests],
                }
            )
    assert len(result) == 80
    return {"words": result, "seeds": SET["seeds"]}


def build():
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "outlines.html"
    template = Path(__file__).with_name("outlines.html").read_text()
    path.write_text(
        template.replace("@PAYLOAD@", json.dumps(payload(), separators=(",", ":")))
    )
    print(path, path.stat().st_size)


if __name__ == "__main__":
    build()
