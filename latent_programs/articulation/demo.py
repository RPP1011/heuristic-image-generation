"""Reproducible direct interventions, with an offline browser for the programs."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from articulation.model import RigModel, layer, world
from regions.palette import recolor

ROOT = Path("cache/articulation")


def manual(model, p, arm, leg):
    q = p
    for j, angle in [(6, -65 * arm), (8, -70 * arm), (11, 45 * leg), (13, 20 * leg)]:
        if angle:
            q = model.turn(q, j, angle)
    actor = layer(q, "actor")
    dims = model.shape(actor["annotation"][6:])
    if leg:
        toe = world(actor, model.pose(q)[15, :2], dims)
        return model.place(q, toe + [-0.075, -0.03])
    if arm:
        hand = world(actor, model.pose(q)[10, :2], dims)
        return model.place(q, hand + [-0.042, -0.04])
    return p


def compare(model, cases):
    board = Image.new("RGB", (1676, 640), "#f6f6ef")
    draw = ImageDraw.Draw(board)

    def label(x, y, s, size, bold=False):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        draw.text((x, y), s, font=font, fill="#133631")

    label(32, 21, "Can the same person go from throwing to kicking?", 37, True)
    label(
        32,
        78,
        "The actor and ball keep their original texture codes. Only the pose and ball coordinates vary.",
        22,
    )
    titles = [
        "Original throw",
        "Move only the ball",
        "Turn four joints by hand",
        "Automatic verb edit",
    ]
    notes = [
        "The hand starts above the head.",
        "The throwing pose is unchanged.",
        "The foot reaches the ball.",
        "The ball ends up near the knee.",
    ]
    for i, (title, note, p) in enumerate(zip(titles, notes, cases)):
        x = 32 + 407 * i
        label(x, 139, title, 23, True)
        board.paste(
            model.render(p).resize((390, 390), Image.Resampling.LANCZOS), (x, 188)
        )
        label(x, 594, note, 19)
    board.save(ROOT / "comparison.png")


def appearance(model, p):
    obj = layer(p, "object")
    key = str(obj["annotation"])
    grid = model.bank["c" + key]
    h, w = grid.shape[:2]
    mask = np.unpackbits(model.bank["m" + key]).reshape(h, 4, w, 4).mean((1, 3))
    edited = recolor(grid, mask, "cyan")
    assert np.array_equal(grid[..., 3:], edited[..., 3:])
    return {
        "row": h // 2,
        "column": w // 2,
        "before": grid[h // 2, w // 2].tolist(),
        "after": edited[h // 2, w // 2].tolist(),
        "changed": int(np.any(grid != edited, axis=2).sum()),
    }


def frame(model, p):
    image = model.render(p).resize((600, 600), Image.Resampling.LANCZOS)
    f = io.BytesIO()
    image.save(f, format="WEBP", quality=92)
    return {
        "program": p,
        "src": "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode(),
    }


def main():
    model = RigModel()
    p = model.compile("a person throwing a ball", 1)
    moved = model.place(p, [0.24, 0.895])
    kick = manual(model, p, 1, 1)
    auto = model.change_action(p, "kick")
    ROOT.mkdir(exist_ok=True, parents=True)
    compare(model, [p, moved, kick, auto])
    key = layer(p, "actor")["annotation"][6:]
    data = {
        "source": model.pose(p).tolist(),
        "shape": model.shape(key).tolist(),
        "tint": appearance(model, p),
        "frames": {"move": frame(model, moved), "auto": frame(model, auto)},
    }
    for a in range(11):
        for b in range(11):
            data["frames"][f"{a},{b}"] = frame(model, manual(model, p, a / 10, b / 10))
    page = Path(__file__).with_name("viewer.html").read_text()
    (ROOT / "inspector.html").write_text(
        page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    )
    (ROOT / "programs.json").write_text(
        json.dumps(
            {
                "original": p,
                "ball": moved,
                "manual": kick,
                "automatic": auto,
                "cell": data["tint"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
