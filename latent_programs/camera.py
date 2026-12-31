"""A film camera written directly as latent tile instructions, in 4px cell units."""

import math

import numpy as np

from vocabulary import encode_tree


def tone(color, delta=0):
    return tuple(max(0, min(31, round(c + delta))) for c in color)


class Board:
    """Overwrite explicit cells, then serialize the active leaves using the codec grammar."""

    def __init__(self):
        self.layers = [np.full((32 >> j, 32 >> j, 8), -1, int) for j in range(4)]

    def set(self, x, y, rgb, *details, size=1):
        j = size.bit_length() - 1
        assert size == 1 << j and x % size == y % size == 0
        assert len(details) <= (1 if j else 2)
        for k in range(j + 1, 4):
            self.layers[k][y >> k, x >> k, 0] = -1
        code = [len(details), *tone(rgb)]
        for key, gain in details:
            code.extend((key, gain))
        self.layers[j][y >> j, x >> j, : len(code)] = code

    def row(self, x, y, w, c, *p):
        for i in range(w):
            self.set(x + i, y, c, *p)

    def bits(self):
        return encode_tree(self.layers, 3)


INK = (2, 3, 4)
STEEL = (24, 24, 23)
WARM = (29, 20, 12)


def body(a, red):
    # Uninterrupted sky is a set of large learned ramps. Leave space for the flash.
    for y in range(32):
        for x in range(32):
            c = tone(WARM, 3 - y * 0.27)
            a.set(x, y, c, (72, 1))
    for x in (0, 24):
        a.set(x, 0, tone(WARM, 2), (242, 4), size=8)
    for x in range(0, 32, 4):
        a.set(x, 28, tone(WARM, -5), (168, 3), size=4)
    # Soft horizontal contact shadow.
    for y, x, w, n in [(24, 4, 26, -6), (25, 5, 25, -5), (26, 8, 20, -2)]:
        for i in range(w):
            a.set(
                x + i,
                y,
                tone((25, 15, 10), n + max(0, 5 - min(i, w - 1 - i))),
                (101, 6 if y != 25 else 8),
            )
    # Chassis. End plates have vertical bevels, the center is brushed alloy.
    for y in range(9, 25):
        for x in range(3, 29):
            c = STEEL
            if y == 9:
                c, p = tone(STEEL, -2), (216, 11)
            elif y < 14:
                c, p = tone(STEEL, 1 - (y - 10) * 1.45), (72, 4)
            elif y == 14:
                c, p = (11, 11, 11), (162, 12)
            elif y == 23:
                c, p = (17, 17, 17), (216, 13)
            elif y == 24:
                c, p = (11, 11, 11), (166, 13)
            else:
                c = (18, 5, 3) if red else (5, 6, 6)
                c, p = tone(c, (16 - y) * 0.3), (9 if (x + y) % 2 else 122, 5)
            if x == 3:
                a.set(x, y, tone(c, -5), p, (140, 10))
            elif x in (4, 27, 28):
                a.set(
                    x,
                    y,
                    tone(c, {4: 2, 27: -2, 28: -7}[x]),
                    p,
                    (6 if x == 28 else 186, 8 if x == 28 else 5),
                )
            else:
                a.set(x, y, c, p)
    # Hardware and engraved rails.
    for x in [2, 29]:
        a.set(x, 12, (11, 12, 12), (21, 12), (162, 9))
        a.set(x, 13, (6, 6, 6), (21, 10), (58, 9))
    for x in range(5, 9):
        a.set(x, 7, (20, 21, 21), (216, 11), (43, 8))
        a.set(x, 8, (13, 14, 15), (166, 11), (43, 7))
    a.row(6, 6, 2, (20, 7, 4), (216, 9))
    a.row(13, 8, 6, (8, 9, 10), (181, 10))
    a.row(14, 8, 4, (15, 15, 15), (227, 10))
    for x in range(23, 27):
        a.set(x, 8, (13, 14, 15), (43, 9), (216, 10))
    # Rangefinder, meter window and indicator.
    for x, w in [(5, 4), (23, 4)]:
        a.row(x, 10, w, (10, 11, 11), (162, 12))
        a.row(x, 11, w, (2, 3, 4), (72, 5))
        a.row(x, 12, w, (10, 11, 11), (58, 12))
        for y in range(10, 13):
            a.set(x, y, (11, 12, 12), (47, 13))
            a.set(x + w - 1, y, (11, 12, 12), (71, 12))
        a.set(x + 1, 11, (6, 11, 12), (234, 11))
        a.set(x + 2, 11, (3, 6, 8), (164, 8))
    a.set(10, 11, (27, 5, 2), (119, 8))
    a.set(11, 11, (7, 7, 7), (21, 8))
    # Ribbed leather grip and the release tab.
    for y in range(15, 23):
        a.set(4, y, (4, 4, 4), (186, 7))
        for x in range(5, 8):
            a.set(x, y, (6, 6, 6), (43, 7), (189, 3))
        a.set(8, y, (4, 4, 4), (47, 8))
    a.set(25, 17, (19, 18, 16), (164, 11), (46, 10))
    a.set(25, 18, (9, 9, 9), (10, 10), (6, 8))
    a.set(24, 18, (4, 4, 4), (71, 7))


# Each row lists oriented, learned step IDs in order of the bright side:
# right, bottom-right, bottom, bottom-left, left, top-left, top, top-right.
EDGE = (
    (71, 127, 58, 13, 47, 164, 162, 68),
    (0, 244, 181, 3, 186, 234, 166, 26),
    (140, 15, 216, 23, 6, 46, 10, 242),
)


def lens(a, amber):
    """Program concentric bands in tile coordinates. No reference pixels."""
    for y in range(10, 24):
        for x in range(10, 24):
            u, v = x - 16.5, y - 16.5
            r = math.hypot(u, v)
            if r > 7.35:
                continue
            direction = round(math.atan2(v, u) * 4 / math.pi) % 8
            light = -(u + v) / r
            metal = tone((14, 15, 15), light * 5)
            bevel = tone((7, 8, 9), light * 2)
            accent = (29, 14, 4) if amber else (4, 17, 21)
            glass = (11, 5, 2) if amber else (2, 7, 10)
            back = tone(accent, max(-10, round(-6 + 2 * u - 2 * v)))
            if not amber:
                back = (max(1, back[0]), *back[1:])
            # Boundaries run from the outermost case to the central aperture.
            bands = [
                (6.85, INK),
                (6.4, metal),
                (5.72, (3, 4, 5)),
                (5.1, bevel),
                (4.58, (2, 2, 3)),
                (4.06, tone((9, 10, 11), -light * 3)),
                (3.62, (1, 2, 3)),
                (3.15, back),
                (2.5, glass),
                (1.75, (1, 1, 2)),
            ]
            c = np.array(a.layers[0][y, x, 1:4], dtype=float)
            strokes = []
            outer = c.copy()
            for radius, color in bands:
                inner = np.array(color)
                if radius < r - 0.5:
                    break
                gap = radius - r
                share = min(1, max(0, gap + 0.5))
                c += (inner - outer) * share
                if share < 0.96 and share > 0.04:
                    delta = (inner - outer).mean()
                    bright = direction if delta < 0 else (direction + 4) % 8
                    fraction = share if delta >= 0 else 1 - share
                    edge = EDGE[0 if fraction < 0.35 else 2 if fraction > 0.65 else 1][
                        bright
                    ]
                    strength = min(
                        15, max(3, round(4 + math.log(max(1, abs(delta)), 1.32) * 1.02))
                    )
                    strokes.append((edge, strength))
                outer = inner
            if not strokes:
                strokes = [(40 if u + v < 0 else 244, 4)]
            a.set(x, y, c, *strokes[:2])
    # Coated-glass catchlights.
    a.set(15, 15, (22, 15, 9) if amber else (12, 22, 24), (234, 13))
    a.set(16, 15, (14, 9, 7) if amber else (7, 11, 13), (164, 14))
    a.set(15, 16, (12, 7, 3) if amber else (4, 10, 14), (164, 11))
    a.set(16, 16, (6, 6, 7), (164, 13))
    a.set(18, 18, (17, 8, 4) if amber else (3, 11, 14), (127, 11))
    a.set(18, 19, (20, 11, 6) if amber else (5, 17, 20), (26, 10))


def flash(a):
    a.row(14, 7, 4, (6, 7, 7), (96, 8))
    for y in range(2, 7):
        a.row(10, y, 12, (4, 5, 6), (162, 9) if y == 2 else (10, 6))
        a.set(10, y, (8, 9, 9), (140, 10))
        a.set(21, y, (6, 6, 7), (6, 9))
    for x in range(11, 21):
        for y, k in [(3, 216), (4, 43), (5, 10)]:
            a.set(
                x,
                y,
                tone((28, 28, 26), -abs(15.5 - x) * 0.8),
                (k, 6 if y == 4 else 11),
                (43, 5),
            )


def program(red=False, amber=False, raised=False):
    a = Board()
    body(a, red)
    lens(a, amber)
    if raised:
        flash(a)
    return a.bits()
