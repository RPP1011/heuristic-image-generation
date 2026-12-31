"""New poses of the same vocabulary, with no changes to either trained bank."""

import hashlib
import json

import numpy as np

from clarity.draw import ROOT, targets
from clarity.framed import Framed
from clarity.model import Isolated


def requests(labels):
    rng = np.random.default_rng(591043)
    names = sorted(labels)
    colors = [
        "amber",
        "blue",
        "purple",
        "crimson",
        "pink",
        "red",
        "teal",
        "green",
        "white",
        "black",
        "brown",
        "gray",
    ]
    for group in ("single", "pair", "tinted"):
        order = rng.permutation(len(names))
        for i, j in enumerate(order):
            a, b = names[j], names[order[(i + 3) % len(names)]]
            if group == "single":
                phrase = a
            elif group == "pair":
                phrase = f"{a} beside {b}"
            else:
                x, y = rng.choice(colors, 2, replace=False)
                phrase = f"{x} {a} above {y} {b}"
            yield group, "catalog view showing " + phrase, int(rng.integers(2**32))


def main():
    baseline = Isolated(original=True)
    framed = Framed()
    records = []
    for idx, (group, text, seed) in enumerate(requests(baseline.classes)):
        for name, m in [("baseline", baseline), ("framed", framed)]:
            p = m.compile(text, seed)
            p["resolution"] = 640
            assert len(p["layers"]) == (1 if group == "single" else 2)
            assert all(bool(r["color"]) == (group == "tinted") for r in p["layers"])
            photo = m.render(p)
            path = ROOT / "draws" / f"confirm-{idx:04d}-{name}.png"
            photo.save(path, compress_level=1)
            records.append(
                {
                    "id": idx,
                    "group": group,
                    "text": text,
                    "seed": seed,
                    "variant": name,
                    "path": str(path),
                    "targets": targets(p, m),
                    "program": p,
                    "rgb_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
                }
            )
        if idx % 40 == 39:
            print("scenes", idx + 1, flush=True)
    (ROOT / "confirm.json").write_text(
        json.dumps(records, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
