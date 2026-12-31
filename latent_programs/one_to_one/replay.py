"""Replay the stored latent. Only NumPy, Pillow, the decoder and its book are needed."""

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

from confluence.code import decode


def main():
    source = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path("run/one_to_one/state.json")
    )
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("replay.png")
    z = json.loads(source.read_text())
    pixels = decode(z)
    Image.fromarray(pixels).save(target)
    print("RGB SHA-256", hashlib.sha256(pixels.tobytes()).hexdigest())


if __name__ == "__main__":
    main()
