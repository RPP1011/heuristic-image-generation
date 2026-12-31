"""Fixed measurements of the shared 32x32 latent grid. No text, masks or pointers."""

import cv2
import numpy as np

# Each group has its own learned coefficient. Left/right and above/below
# differences have no role in the unordered neighborhood control.
WIDTHS = {
    "place": 16,
    "point": 68,
    "tone": 24,
    "texture": 18,
    "near": 42,
    "wide": 42,
    "contrast": 42,
    "axis": 84,
    "extent": 32,
}
ORDERED = ("axis", "extent")
SLICES = {}
start = 0
for name, width in WIDTHS.items():
    SLICES[name] = slice(start, start + width)
    start += width
DIM = start


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-7)


def tents(x, n):
    return np.maximum(
        0, 1 - np.abs(x[..., None] * (n - 1) - np.arange(n, dtype=np.float32))
    )


def one_hot(index, n):
    return np.eye(n, dtype=np.float32)[index]


def location():
    y, x = np.indices((32, 32), dtype=np.float32) / 31
    return (tents(y, 4)[..., None] * tents(x, 4)[..., None, :]).reshape(32, 32, -1)


PLACE = location()


def describe(z):
    """Return 8-bit unit vectors at every potential address. Reflect at borders."""
    if z.shape != (32, 32, 5):
        raise ValueError("expected one latent grid")
    rgb = z[..., :3].astype(np.float32) / 31
    r, g, b = rgb.transpose(2, 0, 1)
    light = (r + 2 * g + b) / 4
    sat = rgb.max(2) - rgb.min(2)
    gain = z[..., 4].astype(np.float32) / 15
    codes = z[..., :3] // 8
    color = codes[..., 0] * 16 + codes[..., 1] * 4 + codes[..., 2]
    point = np.concatenate([one_hot(color, 64), one_hot(z[..., 4] // 4, 4)], 2)
    # Opponent color, brightness, chroma and local edge structure.
    tone = np.concatenate(
        [
            tents(light, 8),
            tents(sat, 4),
            tents((r - g + 1) / 2, 6),
            tents((b - (r + g) / 2 + 1) / 2, 6),
        ],
        2,
    )
    dy, dx = np.gradient(light)
    force = np.clip(np.hypot(dx, dy) * 6, 0, 1)
    angle = (np.arctan2(dy, dx) * 8 / np.pi).round().astype(int) % 8
    texture = np.concatenate(
        [one_hot(angle, 8) * force[..., None], tents(force, 4), tents(gain, 6)], 2
    )
    joint = np.concatenate([tone, texture], 2)
    near = cv2.blur(joint, (5, 5))
    wide = cv2.blur(joint, (13, 13))
    pad = np.pad(near, ((4, 4), (4, 4), (0, 0)), mode="reflect")
    axis = np.concatenate(
        [pad[8:, 4:-4] - pad[:-8, 4:-4], pad[4:-4, 8:] - pad[4:-4, :-8]], 2
    )
    attrs = cv2.blur(np.stack([light, r - g, b - (r + g) / 2, gain], 2), (3, 3))
    pad = np.pad(attrs, ((6, 6), (6, 6), (0, 0)), mode="reflect")
    links = []
    for radius in (2, 6):
        for dy, dx in ((-radius, 0), (radius, 0), (0, -radius), (0, radius)):
            offset = pad[6 + dy : 38 + dy, 6 + dx : 38 + dx]
            links.append(np.abs(attrs - offset))
    extent = np.concatenate(links, 2)
    values = [PLACE, point, tone, texture, near, wide, near - wide, axis, extent]
    if any(
        a.shape[-1] != width for a, width in zip(values, WIDTHS.values(), strict=True)
    ):
        raise ValueError("feature layout mismatch")
    return np.rint(127 * np.concatenate([unit(a) for a in values], axis=2)).astype(
        np.int8
    )
