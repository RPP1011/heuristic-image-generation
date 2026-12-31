"""Executable visual rules. Each parent names four children with signed offsets and gains."""

from pathlib import Path

import numpy as np

from codec import GAIN, normalize

RUN = Path(__file__).parent / "run"


def quadrants(x):
    """[N, s*s] -> [N,4,s*s/4], row major."""
    n = len(x)
    s = int(np.sqrt(x.shape[-1])) // 2
    return x.reshape(n, 2, s, 2, s).transpose(0, 1, 3, 2, 4).reshape(n, 4, s * s)


def assemble(x):
    n = len(x)
    s = int(np.sqrt(x.shape[-1]))
    return x.reshape(n, 2, 2, s, s).transpose(0, 1, 3, 2, 4).reshape(n, 4 * s * s)


def expand(children, rule):
    """Decode [256,4,3] byte triples (child ID, offset + 128, amplitude)."""
    ids, offset, gain = rule.astype(np.int32).transpose(2, 0, 1)
    pieces = (offset[..., None] - 128) + children[ids] * gain[..., None]
    return normalize(assemble(pieces))


def books(path=RUN):
    out = [np.load(path / "book.npy")]
    with np.load(path / "vocabulary.npz") as rules:
        for i in range(1, 4):
            out.append(expand(out[-1], rules[f"g{i}"]))
    return out


def decode(bits, levels, side=128, residual=None):
    """Parse a single tree-coded image. A 4px leaf can have zero, one or two details."""
    it = iter(bits)

    def read(n):
        return int("".join(next(it) for _ in range(n)), 2)

    def visit(y, x, j):
        s = 4 << j
        if j and not read(1):
            for k in range(4):
                visit(y + k // 2 * (s // 2), x + k % 2 * (s // 2), j - 1)
            return
        count = read(1)
        if count and j == 0:
            count += read(1)
        base = np.array([read(5) for _ in range(3)], dtype="f") * (255 / 31)
        patch = np.broadcast_to(base, (s, s, 3)).copy()
        for slot in range(count):
            table = residual if slot and residual is not None else levels[j]
            patch += table[read(8)].reshape(s, s, 1) * GAIN[read(4)]
        image[y : y + s, x : x + s] = patch.clip(0, 255)

    image = np.empty((side, side, 3), np.float32)
    size = 4 << (len(levels) - 1)
    if side % size:
        raise ValueError("incompatible root size")
    for y in range(0, side, size):
        for x in range(0, side, size):
            visit(y, x, len(levels) - 1)
    if next(it, None) is not None:
        raise ValueError("trailing bits")
    return image


def encode_tree(codes, depth):
    """Serialize one selected tree from the dense per-scale encoder grids."""

    def visit(y, x, j):
        a = codes[j][y, x].tolist()
        n = a[0]
        if j and n < 0:
            return "0" + "".join(
                visit(2 * y + i // 2, 2 * x + i % 2, j - 1) for i in range(4)
            )
        tag = ("1" if j else "") + (
            "0" if not n else "1" if j else "10" if n == 1 else "11"
        )
        return (
            tag
            + "".join(f"{v:05b}" for v in a[1:4])
            + "".join(f"{a[4 + 2 * i]:08b}{a[5 + 2 * i]:04b}" for i in range(n))
        )

    return "".join(visit(y, x, depth) for y, x in np.ndindex(codes[depth].shape[:2]))
