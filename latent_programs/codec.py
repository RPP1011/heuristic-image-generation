"""One discrete shape, contrast and RGB level per cell, with no learned decoder."""

import numpy as np

GAIN = np.array([0, 1, 2, 3, 5, 7, 10, 14, 19, 25, 32, 42, 54, 69, 88, 113], np.float32)


def blocks(x):
    """[N, 4h, 4w] to [N,h,w,16], row major."""
    n, h, w = x.shape
    return (
        x.reshape(n, h // 4, 4, w // 4, 4)
        .transpose(0, 1, 3, 2, 4)
        .reshape(n, h // 4, w // 4, 16)
    )


def unpack(b):
    n, h, w = b.shape[:3]
    return b.reshape(n, h, w, 4, 4).transpose(0, 1, 3, 2, 4).reshape(n, 4 * h, 4 * w)


def dc(images):
    n, h, w, _ = images.shape
    return images.reshape(n, h // 4, 4, w // 4, 4, 3).mean((2, 4), dtype=np.float32)


def detail(images):
    x = blocks(images.mean(-1, dtype=np.float32))
    return x - x.mean(-1, keepdims=True)


def normalize(x):
    x = x.astype(np.float32)
    x -= x.mean(-1, keepdims=True)
    return x / np.maximum(np.sqrt((x * x).mean(-1, keepdims=True)), 1e-7)


def dct():
    p = np.arange(4) + 0.5
    a = np.cos(np.outer(np.arange(4) * np.pi / 4, p))
    return normalize(
        np.array(
            [np.outer(a[i], a[j]).ravel() for i in range(4) for j in range(4) if i + j]
        )
    )


def manual():
    """256 signed patterns, starting with DCT, then analytic edges and ridges."""
    atoms = list(dct())
    y, x = np.mgrid[-1.5:2, -1.5:2]
    for angle in np.arange(16) * np.pi / 16:
        r = (x * np.cos(angle) + y * np.sin(angle)).ravel()
        for offset in [-0.85, 0, 0.85]:
            atoms.extend([np.tanh(3 * (r - offset)), np.exp(-3 * (r - offset) ** 2)])
        atoms.append(np.sin(3 * r))
    atoms.append(np.cos(2 * (x * x + y * y)).ravel())
    a = normalize(np.array(atoms))
    return np.vstack([a, -a])


def color_code(c):
    return np.rint(np.clip(c, 0, 255) * (31 / 255)).astype(np.uint8)


def rgb(q):
    return q.astype(np.float32) * (255 / 31)


def encode(images, book):
    x = detail(images)
    scores = x @ book.T / 16
    ids = scores.argmax(-1)
    strength = np.digitize(scores.max(-1), (GAIN[:-1] + GAIN[1:]) / 2)
    return np.concatenate(
        [color_code(dc(images)), ids[..., None], strength[..., None]], -1
    ).astype(np.uint8)


def render(code, book):
    base = rgb(code[..., :3]).repeat(4, 1).repeat(4, 2)
    ac = unpack(book[code[..., 3]] * GAIN[code[..., 4, None]])
    return np.clip(base + ac[..., None], 0, 255)


def heldout(ids):
    # Stable source split, shared by COCO, narrations and every turn of an edit.
    return ((np.asarray(ids, dtype=np.int64) * 2654435761) % 2**32) < 2**32 // 10
