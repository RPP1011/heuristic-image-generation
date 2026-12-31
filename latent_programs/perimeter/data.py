from pathlib import Path

ROOT = Path("run/perimeter")
CACHE = Path("cache/perimeter")
SUPPORTS = ("previous", "local", "rotated", "aligned")
MODES = ("previous", "local", "aligned", "leader")


def unpack(bits, frame, k):
    import numpy as np

    h, w = frame["shape"]
    return np.unpackbits(bits[frame["index"], k], count=h * w).reshape(h, w).astype("f")
