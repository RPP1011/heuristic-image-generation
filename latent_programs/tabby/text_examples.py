"""Construct an editable sign and replace the bus's approximate badge in a copy."""

import json
from pathlib import Path

from .fit import dump

OUT = Path("run/lettering")


def bus_example():
    p = json.loads(Path("run/folio/bus/scene.json").read_text())
    surfaces = p["surfaces"]
    # Retire the fitted stroke and its small photographic details. Keep the
    # plate geometry, lighting, grain and rim from the original reconstruction.
    for name in list(surfaces):
        if name.startswith("badge_"):
            del surfaces[name]
    for key in ("marks", "tone"):
        del surfaces["badge"][key]["letters"]
    surfaces["maker"] = {
        "parent": "plate",
        "depth": 16.5,
        "outline": [50, 186.7, 85.7, 192.7, 83.7, 203.4, 47.8, 197.1],
        "text": {
            "value": "LEYLAND",
            "font": "sans-bold",
            "fit": "stretch",
            "arch": 0.35,
        },
        "tone": {"base": [32, 23, 17]},
    }
    return p


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "bus.json").write_text(dump(bus_example()))
    (OUT / "rename.patch.json").write_text(
        dump({"surfaces/maker/text/value": "COASTAL"})
    )


if __name__ == "__main__":
    run()
