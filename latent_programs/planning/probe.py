"""Measure failures on matched prompts and trace the decisions that diverge."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from planning.data import ROOT
from planning.model import Planner

CASES = [
    (
        "Subject substitution",
        "A horse standing in a grassy field",
        "A giraffe beside an elephant in a field",
    ),
    ("Reversed relation", "A bicycle left of a tree", "A tree left of a bicycle"),
    ("Rebound colors", "A blue vase beside a red cup", "A red vase beside a blue cup"),
    ("Count change", "One zebra in a field", "Two zebras in a field"),
]


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    m = Planner()
    rows = []
    board = Image.new("RGB", (1000, 1150), "#f5f6f2")
    pen = ImageDraw.Draw(board)

    def label(x, y, s, size=16, bold=False, ink="#193834"):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        pen.text((x, y), s, font=font, fill=ink)
        assert pen.textlength(s, font=font) + x < 995

    label(28, 19, "What does changing the words actually change?", 29, True)
    label(
        30,
        70,
        "Each pair shares its starting layout and random draws. Text off removes the prompt after layout selection.",
        17,
    )
    for i, s in enumerate(["Text off", "Prompt A", "Prompt B", "Pixel difference"]):
        label(323 + 167 * i, 115, s, 16, True, "#006758")
    for i, (title, a, b) in enumerate(CASES):
        g, p, _ = m.generate(a, 2)
        h, q, _ = m.generate(b, 2, layout=p["layout"])
        off, _, _ = m.generate(a, 2, mute=("intent",))
        off_b, _, _ = m.generate(b, 2, layout=p["layout"], mute=("intent",))
        assert np.array_equal(off, off_b)
        aa, bb = m.decode(g), m.decode(h)
        diff = np.abs(np.asarray(aa).astype(float) - bb)
        y = 155 + 234 * i
        label(28, y, title, 19, True)
        for j, t in enumerate([a, b]):
            parts = [""]
            for word in t.split():
                if len(parts[-1]) + len(word) > 28:
                    parts.append("")
                parts[-1] = (parts[-1] + " " + word).strip()
            for k, line in enumerate(parts):
                label(
                    28,
                    y + 40 + j * 58 + 21 * k,
                    (("A    " if j == 0 else "B    ") if k == 0 else "      ") + line,
                    15,
                )
        for j, img in enumerate(
            [
                m.decode(off),
                aa,
                bb,
                Image.fromarray(np.minimum(255, 4 * diff).astype(np.uint8)),
            ]
        ):
            board.paste(
                img.resize((158, 158), Image.Resampling.NEAREST), (323 + j * 167, y)
            )
        changes = {
            k: int(np.sum(np.array(v) != q["splits"][k]))
            for k, v in p["splits"].items()
        }
        report = {
            "test": title,
            "a": a,
            "b": b,
            "seed": 2,
            "layout": p["layout"],
            "changes": changes,
            "mean_absolute_difference": float(diff.mean()),
            "sha256": [digest(aa), digest(bb)],
        }
        rows.append(report)
        label(
            30,
            y + 175,
            f"Layout {p['layout']}    /    {sum(changes.values())} of 320 splits changed    /    Mean absolute RGB change {diff.mean():.2f} of 255",
            16,
            True,
            "#006758",
        )
    label(
        30,
        1101,
        "Difference magnified 4×. A changed image alone gives no evidence that the requested object was drawn.",
        16,
    )
    board.save(ROOT / "probe.png")
    Path("run/plan_probes.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
