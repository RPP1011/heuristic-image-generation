"""Hand-written material cells. No photo, caption or object bank is involved."""

import json
from copy import deepcopy

import numpy as np
from PIL import Image

from discovery.geometry import body, component, decode, edit, scene

from .data import ROOT, WORDS
from .generate import paint
from .report import label, sheet


def examples():
    # Two repetitions and one contrasting mark. These are explicit test coordinates.
    def tiles(x):
        g = body(
            x,
            124,
            [
                component(3, -23, -28, 40, 41, -5, [18, 14, 9]),
                component(3, 22, 0, 40, 41, 4, [19, 15, 9]),
                component(5, -18, 28, 35, 42, 0, [3, 6, 15]),
            ],
        )
        g["regions"] = [1, 1, 2]
        return g

    original = scene([tiles(67), tiles(188)], side=256, background=(28, 28, 26))
    dyed = deepcopy(original)
    with np.load(ROOT / "lookup.npz") as f:
        assert f["words"].tolist() == WORDS
        blue = f["rgb"][WORDS.index("blue")]
    assert paint(dyed["groups"][0], blue) == 2
    assert dyed["groups"][0]["parts"][2] == original["groups"][0]["parts"][2]
    bent = edit(dyed, "one", 0, 0, warp=[[10, -22], [25, 16], [10, 5], [-28, 11]])
    for z in (dyed, bent):
        assert z["groups"][1] == original["groups"][1]
        changed = (decode(z) != decode(original)).any(2)
        assert changed.any() and not changed[:, 128:].any()
    assert not np.array_equal(decode(dyed), decode(bent))
    return [original, dyed, bent]


def run():
    page, pen = sheet(
        840,
        385,
        "Hand-authored cells",
        "Two copies of the same coordinates    /    No object inference or source image",
    )
    for i, (name, z) in enumerate(
        zip(
            ["Original", "Blue on the left", "Bend one blue cell"],
            examples(),
            strict=True,
        )
    ):
        (ROOT / f"manual-{i}.json").write_text(json.dumps(z, indent=1) + "\n")
        x = 24 + 268 * i
        label(pen, x, 82, name, 15, True)
        page.paste(Image.fromarray(decode(z)), (x, 108))
    page.save(ROOT / "manual.png")


if __name__ == "__main__":
    run()
