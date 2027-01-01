"""Development ablation. Translate a few PIN++ terms without changing ADE targets."""

import json
from pathlib import Path

from .pilot import FAMILIES, OFFSETS, PREFIX, SYNSETS, ade, conditional, load, pin

ALIASES = {
    ("chair", "backrest"): "back",
    ("table", "table leg"): "leg",
    ("table", "desktop"): "top",
    ("lamp", "lampshade"): "shade",
    ("person", "body"): "torso",
    ("car", "tire"): "wheel",
}


def main():
    train, test = [], []
    for j, key in enumerate(OFFSETS):
        for _, w, h, rows in load(key):
            (test if j % 5 == 4 else train).extend(ade(rows, w, h))
    pinned = []
    for key, prefix in zip(SYNSETS, PREFIX, strict=True):
        parent = FAMILIES.get(prefix, prefix)
        for held, _, name, x in pin(key, prefix):
            if not held:
                pinned.append((parent, ALIASES.get((parent, name), name), x))
    result, rules = conditional(pinned + train, test)
    print(result)
    Path(__file__).with_name("aligned.json").write_text(
        json.dumps({"counts": result, "children": rules}) + "\n"
    )


if __name__ == "__main__":
    main()
