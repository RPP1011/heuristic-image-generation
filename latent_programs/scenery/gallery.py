"""Build a private offline inspection page, using the same random eight per group."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from codec import render
from scenery.explain import BOOK, infer
from scenery.extract import ROOT
from scenery.model import SceneModel
from scenery.samples import select


def uri(im):
    f = io.BytesIO()
    im.save(f, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()


def board(groups, pictures):
    ink = "#172f34"
    accent = "#086d63"
    board = Image.new("RGB", (1380, 1074), "#f7f7f2")
    pen = ImageDraw.Draw(board)

    def label(x, y, s, size=21, bold=False, color=ink):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        pen.text((x, y), s, font=font, fill=color)

    label(38, 26, "What grouped together before the model saw words?", 38, True)
    label(
        40,
        84,
        "Six selected groups  /  Eight randomly sampled held-out photos per row  /  COCO 2017",
        23,
        color=accent,
    )
    for row, i in enumerate([11, 3, 1, 6, 18, 19]):
        y = 146 + row * 145
        r = groups[str(i)]
        label(
            40,
            y + 4,
            f"GROUP {i:02}     {r['hits']} / {r['test_n']} matches",
            18,
            True,
            accent,
        )
        words = r["words"]
        label(40, y + 40, " · ".join(words[:2]), 24, True)
        label(40, y + 80, " · ".join(words[2:]), 18)
        for j, pic in enumerate(pictures[i * 8 : i * 8 + 8]):
            board.paste(pic.resize((119, 119)), (360 + j * 124, y))
    label(
        40,
        1021,
        "A match means any of five words appeared in any caption. Counts cover the full held-out group.",
        21,
    )
    board.save(ROOT / "discovery.png")


def main():
    model = SceneModel()
    groups = json.loads(Path("run/context_probe.json").read_text())["spatial"][
        "captions"
    ]["clusters"]
    data = np.load(ROOT / "examples.npz")
    a = np.load("run/visual_groups.npz")
    idx = select(a["ids"], a["spatial"])
    assert np.array_equal(a["ids"][idx], data["ids"])
    assert np.array_equal(data["groups"], np.repeat(np.arange(24), 8))
    pictures = [
        Image.fromarray(x)
        for x in np.rint(render(data["grid"], model.book)).astype(np.uint8)
    ]
    with np.load(BOOK) as weights:
        params = dict(weights)
    records = [infer(grid, model.book, params) for grid in data["grid"]]
    np.testing.assert_equal([v["tiles"] for v in records], data["motifs"])
    np.testing.assert_equal([v["group"] for v in records], data["groups"])
    board(groups, pictures)
    dog = model.compile("a dog", 1)
    dog["resolution"] = 336
    for i in range(24):
        g = groups[str(i)]
        g["examples"] = [
            {
                "photo": int(data["ids"][k]),
                "src": uri(pictures[k]),
                **records[k],
            }
            for k in range(i * 8, i * 8 + 8)
        ]
        g["options"] = []
        for j in range(3):
            p = model.switch(dog, i, j)
            assert p["layers"][0]["annotation"] == dog["layers"][0]["annotation"]
            plate = p["scene"]["photo"]
            g["options"].append(
                {
                    "photo": plate,
                    "empty": uri(model.backdrop(p)),
                    "placed": uri(model.render(p)),
                    "fixed": uri(model.render(model.switch(dog, i, j, False))),
                }
            )
    template = Path(__file__).with_name("viewer.html").read_text()
    (ROOT / "gallery.html").write_text(
        template.replace("/*DATA*/null", json.dumps(list(groups.values()))).replace(
            "DOG_ID", str(dog["layers"][0]["annotation"])
        )
    )
    print("Built", ROOT / "gallery.html")


if __name__ == "__main__":
    main()
