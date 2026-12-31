"""Contact sheets of native decoder output, control results and fitted masks."""

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from pigments.report import SUB, label, sheet

from .inverse import record
from .motion import WORDS
from .scene import ROOT, SEED, planted


def read(key):
    return json.loads((ROOT / (key + ".json")).read_bytes())


def load(name):
    return Image.open(ROOT / (name + ".png")).convert("RGB")


def member(f, k):
    return Image.open(BytesIO(f.read(k + ".png"))).convert("RGB")


def row(page, draw, y, heads, images, notes):
    for i, (title, img, note) in enumerate(zip(heads, images, notes, strict=True)):
        x = 24 + 272 * i
        label(draw, x, y, title, 16, True)
        page.paste(img, (x, y + 28))
        label(draw, x, y + 34 + img.height, note, 13, False, SUB)


def direct():
    record("zebra-written", planted("zebra"))
    page, pen = sheet(
        1120,
        422,
        "A red zebra above a blue zebra",
        "Seed 1049    /    Same decoder throughout. The first three panels share the setting and parent transforms. The last bypasses the text planner.",
    )
    row(
        page,
        pen,
        87,
        ["Prompt output", "Only the lower pose", "Both poses", "Written from weights"],
        [load("zebra-" + code) for code in ["00", "lower", "11", "written"]],
        [
            "Poses 1 and 3.",
            "Pose 0 replaces pose 3.",
            "Both use learned pose 0.",
            "Explicit placement and pigments.",
        ],
    )
    page.save(ROOT / "zebras.png")


def example():
    page, pen = sheet(
        1120,
        1006,
        "Where did the zebra’s legs go?",
        "A red zebra above a blue zebra    /    Seed 1049    /    Same decoder, background and parent transforms. All full scenes are 256 × 256.",
    )
    row(
        page,
        pen,
        88,
        ["Prompt output", "Material only", "Outline and links only", "Both together"],
        [load("zebra-" + code) for code in ("00", "01", "10", "11")],
        [
            "The lower subject is cut short.",
            "Stripes stop at the old edge.",
            "New silhouette, misplaced stripes.",
            "Pose 0 supplies both fields.",
        ],
    )
    label(
        pen,
        24,
        425,
        "Inside the lower pose   /   Same three observations and alignment",
        19,
        True,
    )
    label(
        pen,
        24,
        455,
        "Only the priority of observation C changes. Error is measured against the full priority change on the right. Each crop shows the lower 148 rows.",
        14,
        False,
        SUB,
    )
    codes = ["00000", "01111", "10000", "11111"]
    with ZipFile(ROOT / "zebra-bands.zip") as f:
        scores = read("bands")["examples"]["zebra"]["rows"]
        row(
            page,
            pen,
            492,
            [
                "Original weights",
                "Everything except outline",
                "Outline only",
                "All five switches",
            ],
            [member(f, k).crop((0, 108, 256, 256)) for k in codes],
            [f"Mean error  {scores[k]['mae']:.1f} / 255" for k in codes],
        )
    label(pen, 24, 716, "Counterexample   /   A red bird above a blue bird", 19, True)
    row(
        page,
        pen,
        756,
        ["Prompt output", "Material only", "Outline and links only", "Both together"],
        [
            load("bird-" + code).crop((0, 0, 256, 152))
            for code in ("00", "01", "10", "11")
        ],
        [
            "Upper 152 rows of each render.",
            "The outline cuts across the image.",
            "Unrelated cells become visible.",
            "The same substitution fails.",
        ],
    )
    label(
        pen,
        24,
        970,
        "Selected after viewing 80 words. These interventions explain individual failures. They do not establish a general recognition gain.",
        14,
        False,
        SUB,
    )
    page.save(ROOT / "comparison.png")


def flight():
    page, pen = sheet(
        1120,
        795,
        "Why the same pixels can hide different controls",
        "A red airplane above a blue airplane    /    Seed 1049    /    The written reference uses two instances of the same first learned pose.",
    )
    row(
        page,
        pen,
        85,
        [
            "Prompt output",
            "Place the parents",
            "Also share the pose",
            "Written reference",
        ],
        [load(k) for k in ["0000", "0100", "0110", "1111"]],
        [
            "Correct colors and ordering.",
            "Same cells, new transforms.",
            "Original color routine and setting.",
            "Explicit setting and pigments.",
        ],
    )
    label(
        pen,
        24,
        423,
        "Change only the links   /   Select cell index 144, then move 12 units right and 8 up",
        19,
        True,
    )
    row(
        page,
        pen,
        466,
        ["Original links", "Split links", "Move original", "Move split"],
        [load(k) for k in ["1111", "twin", "moved", "twin-moved"]],
        [
            "385 cells selected.",
            "196 selected. Identical pixels.",
            "The larger region moves.",
            "6,938 pixels differ after moving.",
        ],
    )
    page.save(ROOT / "airplanes.png")


def motion():
    data = read("motion")
    page, pen = sheet(
        1120,
        1100,
        "Can one movement predict another?",
        "First observe a move right and up. Predict a move left and down. The click, displacement, opacity and parent transforms are supplied.",
    )
    x = 24
    for i, (name, d) in enumerate(
        zip(
            [
                "Still frame",
                "Move every cell",
                "Reversed cue",
                "Observed move",
                "True binding",
            ],
            data["summary"]["all"]["means"],
            strict=True,
        )
    ):
        left = x + i * 216
        label(pen, left, 94, name, 16, True)
        label(pen, left, 122, f"{d[0][0] * 100:.1f}% overlap", 18)
        label(pen, left, 152, f"{d[1][0]:.2f} edit error", 15, False, SUB)
    label(
        pen, 24, 213, "Effect error across all 80 words   /   Lower is better", 17, True
    )
    for tick in (0, 40, 80):
        y = 398 - int(1.65 * tick)
        pen.line((24, y, 1062, y), fill="#d6dfd9")
        label(pen, 1071, y - 10, str(tick), 12, False, SUB)
    for i, w in enumerate(WORDS):
        x = 24 + 13 * i
        values = data["rows"][w]
        for m, dx, c in [("static", 0, "#baa993"), ("motion", 5, "#187461")]:
            v = values[m]["effect_mae"]
            pen.rectangle((x + dx, 398 - int(v * 1.65), x + dx + 4, 398), fill=c)
    label(
        pen,
        24,
        410,
        "Sand shows still RGB. Green uses the extra observation. Motion helped on 78 words. The two regressions are included below.",
        14,
        False,
        SUB,
    )
    with ZipFile(ROOT / "motion.zip") as f:
        for i, w in enumerate(["airplane", "banana", "snowboard"]):
            names = ["target", "static", "motion", "oracle"]

            def result(k, w=w):
                return (
                    f"{data['rows'][w][k]['effect_mae']:.2f} mean edit error"
                    if k != "target"
                    else "Target after the new edit"
                )

            row(
                page,
                pen,
                468 + i * 208,
                [w.title(), "Still frame", "Observed move", "True binding"],
                [member(f, w + "/" + k).crop((0, 0, 256, 142)) for k in names],
                list(map(result, names)),
            )
    page.save(ROOT / "motion.png")


def overview():
    for j in range(4):
        page, pen = sheet(
            1248,
            1220,
            f"All 80 words   /   Panel {j + 1} of 4",
            "Each pair shows the ordinary prompt on the left and the written pose on the right. Seed 1049. The test measures color and order only.",
        )
        with ZipFile(ROOT / "renders.zip") as f:
            for i, w in enumerate(WORDS[20 * j : 20 * (j + 1)]):
                x = 24 + 300 * (i % 4)
                y = 89 + 224 * (i // 4)
                label(pen, x, y, w, 17, True)
                for m, code in enumerate(["0000", "1111"]):
                    im = member(f, f"{w}-{SEED}/" + code)
                    page.paste(
                        im.resize((140, 140), Image.Resampling.LANCZOS),
                        (x + 144 * m, y + 29),
                    )
                for m, code in enumerate(["0000", "1111"]):
                    label(
                        pen,
                        x + 144 * m,
                        y + 181,
                        ["Prompt", "Written"][m],
                        13,
                        False,
                        SUB,
                    )
        page.save(ROOT / ("words-" + str(j) + ".png"))


def registration():
    page, pen = sheet(
        968,
        1040,
        "One lower zebra, three source observations",
        "Rows change the registration anchor. Columns change which observation receives the most weight.",
    )
    data = read("anchor")["zebra"]
    for i, k in enumerate(data["sources"]):
        label(pen, 150 + 271 * i, 94, f"Weight {'ABC'[i]}  ·  {k}", 16, True)
        label(pen, 24, 181 + 168 * i, "Align " + "ABC"[i], 16, True)
        for j in range(3):
            page.paste(
                load(f"zebra-order-{i}{j}").crop((0, 108, 256, 256)),
                (150 + 271 * j, 127 + 168 * i),
            )
    label(pen, 24, 661, "Where registration moves the shared support", 18, True)
    label(
        pen,
        24,
        693,
        "Columns show the input masks A, B and C. Each row uses those same three inputs. White marks the inferred subject.",
        14,
        False,
        SUB,
    )
    with np.load(ROOT / "anchor.npz") as f:
        for i, row_images in enumerate(f["zebra"]):
            y = 720 + i * 77
            label(
                pen, 24, y + 22, ["Input", "Align A", "Align B", "Align C"][i], 14, True
            )
            for j, m in enumerate(row_images):
                page.paste(
                    Image.fromarray(np.where(m, 255, 0).astype("u1")).resize(
                        (72, 72), Image.Resampling.NEAREST
                    ),
                    (245 + 271 * j, y),
                )
    page.save(ROOT / "registration.png")


if __name__ == "__main__":
    direct()
    example()
    flight()
    motion()
    registration()
    overview()
