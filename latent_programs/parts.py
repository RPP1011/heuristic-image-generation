"""Three hand-programmed vehicles sharing wheels, chassis, trim and window parts.

Coordinates are in 4px cells. The painter writes decoder fields, never RGB pixels.
"""

import numpy as np

from vocabulary import encode_tree

NAMES = ["Taxi", "Bus", "Truck"]
INK = (2, 3, 5)
TYRE = (3, 4, 6)
CHROME = (21, 24, 24)
CREAM = (31, 30, 26)
RUBY = (27, 4, 5)
GOLD = (31, 22, 2)
JADE = (1, 17, 17)
GLASS = (6, 13, 17)


class Parts:
    def __init__(self):
        self.codes = [np.zeros((32 >> j, 32 >> j, 8), int) for j in range(4)]
        for a in self.codes:
            a[:, :, 0] = -1

    def stamp(self, x, y, c, id_=0, g=0, w=1, h=1, extra=(0, 0)):
        """Repeat a leaf across the requested grid rectangle, with an optional second detail."""
        self.codes[0][y : y + h, x : x + w] = [
            int(g > 0) + int(extra[1] > 0),
            *c,
            id_,
            g,
            *extra,
        ]

    def scene(self):
        t = self.stamp
        # Recessed curbstone, road and contact shadow
        t(0, 24, (17, 20, 21), 162, 9, 32)
        t(0, 25, (19, 22, 23), 101, 3, 32, 7)
        t(2, 25, (13, 16, 18), 72, 8, 28)
        t(4, 24, (5, 8, 12), 72, 7, 24)
        t(1, 25, (17, 20, 21), 3, 5)
        t(30, 25, (17, 20, 21), 26, 5)
        for x in (0, 12, 26):
            t(x, 29, CREAM, 10, 9, min(7, 32 - x))
        # Low skyline behind the vehicle
        for x, y, w in [
            (0, 16, 3),
            (3, 19, 2),
            (5, 15, 3),
            (8, 17, 6),
            (14, 19, 5),
            (19, 18, 5),
            (24, 15, 3),
            (27, 17, 3),
            (30, 14, 2),
        ]:
            t(x, y, (21, 27, 28), 101, 3, w, 24 - y)
            t(x, y, (20, 26, 28), 140, 5, 1, 24 - y)
        for x, y in [(0, 9), (21, 4)]:
            t(x, y, CREAM, 10, 4, 8)
            t(x + 2, y - 1, CREAM, 101, 2, 5)
            t(x + 3, y - 2, CREAM, 72, 2, 2)
            t(x + 1, y - 1, (29, 30, 27), 73, 8)
            t(x + 5, y - 2, (29, 30, 27), 3, 8)

    def finish(self):
        # Fill unoccupied sky with the largest available aligned learned ramp.
        def visit(x, y, j):
            s = 1 << j
            region = self.codes[0][y : y + s, x : x + s, 0]
            if (region < 0).all():
                k = min(8, round((y + 0.5 * s) / 2.5))
                self.codes[j][y // s, x // s] = [
                    1,
                    18 + k,
                    26 + k // 2,
                    29,
                    [101, 235, 86, 117][j],
                    [1, 2, 3, 5][j],
                    0,
                    0,
                ]
            elif j:
                for q in range(4):
                    visit(x + (q % 2) * s // 2, y + (q // 2) * s // 2, j - 1)

        for y in range(0, 32, 8):
            for x in range(0, 32, 8):
                visit(x, y, 3)
        return encode_tree(self.codes, 3)

    def wheel(self, x):
        t = self.stamp
        # Six-cell tyre with chamfered shoulders, steel rim and centre button.
        t(x - 2, 19, TYRE, 216, 4, 4, 6)
        t(x - 3, 20, TYRE, 72, 4, 6, 4)
        for dx, dy, k in [(-3, 19, 164), (2, 19, 68), (-3, 24, 13), (2, 24, 127)]:
            t(x + dx, dy, (7, 9, 11), k, 11)
        t(x - 1, 20, CHROME, 216, 11, 2)
        t(x - 1, 23, (15, 18, 19), 10, 11, 2)
        t(x - 2, 21, (17, 20, 21), 140, 11, 1, 2)
        t(x + 1, 21, (13, 16, 18), 6, 11, 1, 2)
        for dx, dy, k in [(-2, 20, 127), (1, 20, 13), (-2, 23, 68), (1, 23, 164)]:
            t(x + dx, dy, (8, 10, 12), k, 12)
        t(x - 1, 19, (5, 6, 8), 162, 6, 2)
        t(x - 2, 19, (5, 6, 8), 164, 9)
        t(x + 1, 19, (5, 6, 8), 68, 9)
        t(x - 2, 24, (4, 6, 9), 13, 7)
        t(x + 1, 24, (4, 6, 9), 127, 7)
        t(x - 3, 20, (5, 6, 8), 164, 9)
        t(x + 2, 20, (5, 6, 8), 68, 9)
        t(x - 1, 21, (13, 16, 17), 68, 9, extra=(13, 7))
        t(x, 21, (12, 15, 17), 164, 8)
        t(x - 1, 22, (11, 13, 16), 127, 8)
        t(x, 22, (9, 12, 14), 13, 7)

    def chassis(self):
        t = self.stamp
        t(3, 22, INK, 10, 5, 26, 1)
        t(2, 21, (13, 16, 18), 162, 10, 28)
        t(2, 22, (8, 10, 13), 10, 8, 3)
        t(27, 22, (8, 10, 13), 10, 8, 3)
        t(2, 19, RUBY, 72, 8, 1, 2)
        t(28, 19, (31, 28, 16), 10, 10, 2)
        t(29, 20, (12, 12, 12), 227, 9)
        self.wheel(8)
        self.wheel(24)

    def window(self, x, y, w, h):
        t = self.stamp
        t(x, y, GLASS, 101, 4, w, h)
        t(x, y, GLASS, 216, 8, w)
        t(x, y + h - 1, (9, 17, 20), 10, 10, w)
        t(x, y, (6, 12, 16), 140, 8, 1, h)
        t(x + w - 1, y, (6, 12, 16), 6, 8, 1, h)
        for i in range(min(w - 1, h)):
            t(x + w - i - 2, y + i, (12, 20, 23), 117, 10)
        t(x, y + h - 1, (6, 11, 14), 10, 8, extra=(140, 7))

    def handle(self, x, y):
        self.stamp(x, y, (11, 11, 12), 227, 11)

    def taxi(self):
        t = self.stamp
        # Scalloped roofline, distant pillars and illuminated dispatch sign.
        t(8, 11, GOLD, 162, 8, 12)
        t(13, 9, INK, 216, 5, 4, 2)
        t(13, 10, (30, 27, 15), 43, 10, 4)
        t(7, 12, GOLD, 140, 6, 14, 5)
        self.window(8, 12, 6, 5)
        self.window(15, 12, 5, 5)
        for i in range(5):
            t(7 - i // 2, 12 + i, GOLD, 140, 8, 1 + i // 2)
            t(20, 12 + i, GLASS, 72, 4, 1 + i)
            t(20 + i, 12 + i, (20, 18, 11), 3, 14)
        t(2, 17, GOLD, 162, 9, 27)
        t(2, 18, GOLD, 72, 4, 28, 3)
        t(2, 17, (30, 17, 2), 216, 11, 2)
        t(2, 18, GOLD, 140, 9, 1, 2)
        t(29, 17, (27, 24, 13), 3, 12)
        t(11, 20, (24, 14, 1), 10, 7, 10)
        for x in range(11, 21):
            t(x, 19, INK if x % 2 else (30, 26, 13), 166, 4)
        t(15, 17, (27, 16, 2), 140, 9, 1, 4)
        self.handle(9, 18)
        self.handle(16, 18)
        t(22, 16, INK, 162, 7, 2)
        t(2, 16, (25, 17, 2), 10, 11, 4)
        t(7, 11, (28, 24, 15), 15, 10)
        t(20, 11, (28, 24, 15), 68, 10)
        t(6, 12, (28, 24, 15), 15, 11)
        t(6, 13, GOLD, 140, 7)
        t(5, 14, (28, 24, 15), 15, 11)
        t(5, 15, GOLD, 140, 7)
        t(6, 14, GLASS, 117, 6)
        t(6, 15, GLASS, 101, 4)
        t(6, 16, (9, 17, 20), 10, 10)

    def bus(self):
        t = self.stamp
        t(2, 7, RUBY, 72, 3, 28, 14)
        t(3, 6, (30, 10, 9), 162, 9, 26)
        t(2, 6, (28, 17, 15), 164, 13)
        t(29, 6, (28, 17, 15), 68, 13)
        for y in (8, 14):
            for x in (3, 7, 11, 15, 19, 23):
                self.window(x, y, 3, 4)
            self.window(27, y, 3, 4)
        t(2, 12, (21, 2, 4), 10, 8, 28)
        t(2, 13, (31, 23, 11), 10, 9, 28)
        t(2, 18, (31, 23, 11), 10, 11, 28)
        t(26, 12, (27, 7, 4), 6, 8, 1, 8)
        t(11, 19, (23, 2, 4), 101, 5, 10, 2)
        t(14, 19, CREAM, 166, 5, 4)
        t(14, 20, CREAM, 181, 6, 4)
        t(15, 19, (1, 6, 13), 10, 5, 2, 2)
        # Paired doors with narrow reinforced side windows
        for x in (3, 4):
            t(x, 14, (5, 7, 9), 71, 6, 1, 7)
            t(x, 15, (8, 17, 19), 21, 10, 1, 4)
        t(27, 12, INK, 166, 5, 3)
        t(28, 12, (31, 25, 9), 43, 10)

    def truck(self):
        t = self.stamp
        t(2, 8, (29, 27, 21), 72, 2, 17, 13)
        t(2, 8, (22, 21, 19), 140, 11, 1, 13)
        t(3, 8, CREAM, 162, 8, 16)
        for y in (9, 19):
            t(3, y, (26, 24, 19), 43, 4, 15)
        t(3, 20, (21, 20, 18), 10, 9, 16)
        t(18, 8, (22, 21, 18), 6, 10, 1, 12)
        # Arrow tip from paired diagonal edges
        t(5, 13, RUBY, 72, 4, 9, 2)
        t(4, 13, (28, 9, 7), 72, 6)
        for i in range(4):
            for y in (10 + i, 17 - i):
                t(11, y, RUBY, 72, 3, 1 + i)
                t(12 + i, y, (29, 16, 13), 73 if y >= 14 else 26, 13)
        t(19, 11, JADE, 162, 10, 8)
        t(19, 12, JADE, 72, 3, 8, 9)
        self.window(20, 12, 5, 5)
        t(26, 12, GLASS, 125, 5, 1, 5)
        t(27, 13, JADE, 6, 9, 1, 4)
        t(27, 12, (15, 22, 23), 3, 12)
        t(20, 17, JADE, 162, 8, 9)
        t(27, 18, JADE, 72, 5, 3, 3)
        t(28, 20, (4, 7, 9), 43, 6)
        self.handle(20, 18)
        t(27, 15, INK, 125, 8, 2)
        t(28, 14, (9, 12, 14), 6, 8, 1, 2)


def program(name):
    """Return a 128px tree bitstream for the joint vocabulary, seed 410."""
    model = Parts()
    model.scene()
    {"Taxi": model.taxi, "Bus": model.bus, "Truck": model.truck}[name]()
    model.chassis()
    return model.finish()
