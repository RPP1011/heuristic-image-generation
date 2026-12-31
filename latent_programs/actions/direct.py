"""Isolate an RGB-code edit and a single position edit from a verb change."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from actions.inspect_programs import layer
from actions.model import ActionModel
from regions.palette import recolor


def main():
    model = ActionModel()
    p = model.compile("a person throwing a ball", 1)
    original = model.render(p)
    obj = layer(p, "object")
    key = str(obj["annotation"])
    grid = model.bank["c" + key]
    h, w = grid.shape[:2]
    alpha = np.unpackbits(model.bank["m" + key]).reshape(h, 4, w, 4).mean((1, 3))
    edited = recolor(grid, alpha, "cyan")
    assert np.array_equal(grid[..., 3:], edited[..., 3:])
    model.bank["c" + key] = edited
    tinted = model.render(p)
    model.bank["c" + key] = grid
    moved = deepcopy(p)
    layer(moved, "object")["center"] = [0.24, 0.895]
    translated = model.render(moved)
    new = model.compile("a person kicking a ball", 1)
    assert layer(new, "object")["annotation"] == obj["annotation"]
    # Check all changes against the support of the two ball layers plus their shadows.
    delta = np.any(np.asarray(translated) != np.asarray(original), axis=2)
    expected = np.zeros_like(delta)
    for program in [p, moved]:
        ball = layer(program, "object")
        w, h = [round(t * 1024) for t in ball["size"]]
        x, y = [round(t * 1024 - d / 2) for t, d in zip(ball["center"], (w, h))]
        expected[max(0, y - 66) : y + h + 94, max(0, x - 72) : x + w + 88] = True
    assert delta.any() and not delta[~expected].any()
    report = {
        "original": p,
        "edited_ball_cells": int(np.any(grid != edited, axis=-1).sum()),
        "changed_tint_pixels": int(
            np.any(np.asarray(original) != np.asarray(tinted), axis=2).sum()
        ),
        "position_edit": layer(moved, "object")["center"],
        "changed_position_pixels": int(delta.sum()),
        "outside_position_support": int(delta[~expected].sum()),
        "new_actor": new,
    }
    root = Path("cache/actions")
    (root / "direct.json").write_text(json.dumps(report, indent=2) + "\n")
    board = Image.new("RGB", (1576, 638), "#f8f7f2")
    draw = ImageDraw.Draw(board)

    def text(x, y, s, size=19):
        draw.text(
            (x, y), s, font=ImageFont.truetype("DejaVuSans.ttf", size), fill="#15332e"
        )

    text(32, 22, "How much control does a direct edit give us?", 39)
    text(
        32,
        82,
        "Each variation starts from the same throwing program. Only the last view selects a different actor.",
        22,
    )
    for i, (label, im, note) in enumerate(
        [
            ("Original", original, "Ball near the raised hand"),
            ("Recolor the ball", tinted, "RGB cells only · same detail codes"),
            ("Move the ball", translated, "Center only · same size and actor"),
            ("Request a kick", model.render(new), "Same ball · new person and pose"),
        ]
    ):
        x = 32 + i * 382
        text(x, 153, label, 23)
        board.paste(im.resize((364, 364)), (x, 197))
        text(x, 576, note, 18)
    board.save(root / "direct.png")
    print({k: v for k, v in report.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
