"""Recolor and then bend one subject. Save a complete editable scene."""

import argparse
import json
from pathlib import Path

from PIL import Image

from discovery.geometry import decode

from .studio import bent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--mix", type=float, nargs=3, required=True)
    parser.add_argument("--out", type=Path, default=Path("bent"))
    a = parser.parse_args()
    try:
        z = bent(a.prompt, a.seed, a.subject, a.mix)
    except ValueError as e:
        parser.error(str(e))
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "state.json").write_text(json.dumps(z, separators=(",", ":")) + "\n")
    Image.fromarray(decode(z)).save(a.out / "image.png")


if __name__ == "__main__":
    main()
