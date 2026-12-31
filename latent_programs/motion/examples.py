"""Plot the first moving hits and misses. The contact sheet stays local."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import codec

from .edit import apply_edit, destinations, encode_motion
from .forecast import options
from .pilot import TIMES, masks
from .source import ROOT, scenes


def find():
    found = {}
    book = np.load("run/book.npy")
    for s in scenes("test", 2):
        before = len(found)
        for t in TIMES:
            if len(found) > before:
                break
            frames = s["rgb"][t - 2 : t + 1]
            motion = encode_motion(*frames[1:])
            target, _, regions = masks(s, t)
            dest = destinations(target)
            pred = destinations(motion.astype(float) / 4)
            _, _, obs = options(frames)
            control = destinations(obs["forecast"])
            for y, x in np.argwhere(regions["visible"]):
                if len(found) > before:
                    break
                truth = dest[y, x]
                if (
                    np.array_equal(truth, [x, y])
                    or not ((truth >= 0) & (truth < 32)).all()
                ):
                    continue
                hit = np.array_equal(pred[y, x], truth)
                fixed = np.array_equal(control[y, x], truth)
                key = (hit, fixed)
                if key in found or not ((pred[y, x] >= 0) & (pred[y, x] < 32)).all():
                    continue
                code = codec.encode(s["rgb"][t : t + 2], book)
                edit, trace = apply_edit(code[1], motion, (x, y), (18, -14, -12))
                trace.update(
                    clip=s["id"],
                    t=t,
                    target=truth.tolist(),
                    control=control[y, x].tolist(),
                    hit=hit,
                    fixed_hit=fixed,
                )
                images = codec.render(np.stack([code[0], code[1], code[1], edit]), book)
                found[key] = (np.rint(images).astype("uint8"), trace)
                if len(found) == 4:
                    return [
                        found[k]
                        for k in [
                            (True, False),
                            (False, True),
                            (True, True),
                            (False, False),
                        ]
                    ]
    raise RuntimeError("did not encounter all outcomes")


def main():
    cv2.setNumThreads(1)
    examples = find()
    page = Image.new("RGB", (1160, 1130), "#f4f3ef")
    draw = ImageDraw.Draw(page)

    def label(x, y, s, size=18, bold=False, color="#182633"):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        draw.text((x, y), s, font=font, fill=color)

    label(30, 20, "Where does the edit land?", 34, True)
    label(
        30,
        71,
        "Four individual forecasts on MOVi-E   /   4 × 4 pixel cells   /   local crops of decoded frames",
        19,
    )
    for i, title in enumerate(
        ["Current cell", "Next · observed", "Next · forecast", "Next · edited"]
    ):
        label(197 + 239 * i, 118, title, 19, True)
    for j, (imgs, r) in enumerate(examples):
        y = 157 + j * 233
        label(
            30,
            y + 27,
            "HIT" if r["hit"] else "MISS",
            23,
            True,
            "#007958" if r["hit"] else "#bf4624",
        )
        label(30, y + 65, f"Clip {r['clip']}", 17)
        label(30, y + 95, f"Frame {r['t']} → {r['t'] + 1}", 15)
        label(30, y + 132, "Old tracker", 15)
        label(30, y + 154, "hit" if r["fixed_hit"] else "miss", 17, True)
        origin = np.clip(np.array(r["from"]) - 7, 0, 18)
        a, b = origin * 4
        for i, (im, k) in enumerate(zip(imgs, ["from", "target", "to", None])):
            x = 197 + 239 * i
            page.paste(
                Image.fromarray(im[b : b + 56, a : a + 56]).resize(
                    (224, 224), Image.Resampling.NEAREST
                ),
                (x, y),
            )
            if k:
                u, v = (np.array(r[k]) - origin) * 16
                draw.rectangle(
                    [x + u - 2, y + v - 2, x + u + 17, y + v + 17],
                    outline="#122029",
                    width=4,
                )
                draw.rectangle(
                    [x + u - 1, y + v - 1, x + u + 16, y + v + 16],
                    outline=["#ffdb44", "#61ffcd", "#ffdb44"][i],
                    width=2,
                )
    label(
        30,
        1097,
        "One example per outcome, selected in dataset order. Frames start at zero. The edit changes only three RGB5 values.",
        16,
    )
    page.save(ROOT / "edits.png")
    Path("run/motion_examples.json").write_text(
        json.dumps([r for _, r in examples], indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
