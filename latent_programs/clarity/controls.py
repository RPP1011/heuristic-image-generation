"""Follow-up controls on the same development draws. No change to either fit."""

import hashlib
import json
from copy import deepcopy

from clarity.draw import ROOT, targets
from clarity.model import Isolated
from regions.material import recolor


class Control(Isolated):
    def codes(self, layer):
        if layer["tint"] != "shaded":
            return super().codes(layer)
        code, mask = super().codes({**layer, "color": None, "tint": "global"})
        h, w = code.shape[:2]
        return recolor(
            code, mask.reshape(h, 4, w, 4).mean((1, 3)), layer["color"]
        ), mask


def modify(program, variant):
    p = deepcopy(program)
    for layer in p["layers"]:
        if variant in ("smaller", "half"):
            q = 0.72 if variant == "smaller" else 0.5
            layer["size"] = [s * q for s in layer["size"]]
        elif variant == "natural":
            layer["color"] = None
        elif variant == "shaded":
            layer["tint"] = "shaded"
        else:
            raise ValueError(variant)
    return p


def run():
    model = Control(original=True)
    rows = []
    for record in json.loads((ROOT / "manifest.json").read_text()):
        if record["variant"] != "original" or record["group"] not in (
            "single",
            "tinted",
        ):
            continue
        for variant in (
            ["smaller", "half"]
            if record["group"] == "single"
            else ["natural", "shaded"]
        ):
            program = modify(record["program"], variant)
            photo = model.render(program)
            path = ROOT / "draws" / f"{record['id']:04d}-{variant}.png"
            photo.save(path, compress_level=1)
            rows.append(
                {
                    **record,
                    "program": program,
                    "variant": variant,
                    "path": str(path),
                    "targets": targets(program, model),
                    "rgb_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
                }
            )
    assert len(rows) == 320
    (ROOT / "controls.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
