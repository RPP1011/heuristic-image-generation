"""Perched toucan, written in tree decoder codes. The unit of placement is 4 px."""

import numpy as np

from vocabulary import encode_tree


def program():
    # A value in a row is a colour triplet and one or two (index, gain) pairs.
    cells = {}

    def tile(x, y, tint, key, amp, *detail):
        cells[x, y] = (tint, key, amp, *detail)

    def run(y, start, stop, tint, key=72, amp=3):
        for x in range(start, stop):
            tile(x, y, tint, key, amp)

    def stripe(y, start, colors, key=72, amp=3):
        for i, c in enumerate(colors):
            tile(start + i, y, c, key, amp)

    # Overhanging foliage. Repeat diagonal ridges for a folded leaf.
    for j, (lo, hi) in enumerate([(0, 9), (0, 7), (0, 5), (0, 3), (0, 2), (0, 1)]):
        run(j, lo, hi, (5, 18, 16), 25, 5)
    for j in range(6):
        tile(5 - j, j, (9, 22, 19), 25, 7)
    for y, start in enumerate([26, 28, 30, 31]):
        run(y, start, 32, (4, 17, 17), 3, 5)
    for j in range(5):
        run(6 + j, 0, 1 + j, (6, 20, 17), 80, 5)
        tile(j, 6 + j, (12, 24, 21), 3, 7)
    for y, start in [(18, 31), (19, 29), (20, 27), (21, 25), (22, 24), (23, 23)]:
        run(y, start, 32, (8, 21, 17), 117, 5)
        for x in range(start, 32):
            if (x + y) % 4 == 0:
                tile(x, y, (6, 19, 16), 25, 7)
    # Tail behind the perch.
    navy = (2, 3, 6)
    for y in range(20, 31):
        start = 6 - (y - 20) // 2
        w = 4 if y < 29 else 3
        stripe(y, start, [(3, 7, 11), navy, (4, 6, 10), navy][:w], 25, 4)
    # Rosewood bough with highlights and grain.
    for x in range(24):
        tile(x, 25, (15, 8, 6), 162, 7, 178, 4)
        tile(x, 26, (9, 5, 5), 10, 6)
    for j in range(6):
        tile(21 + j, 25 - j, (12, 6, 5), 25, 7)
    for j, (lo, hi) in enumerate([(24, 26), (24, 27), (24, 27), (25, 27)]):
        run(18 + j, lo, hi, (2, 13, 12), 80, 5)
    for j in range(3):
        run(21 + j, 26 + j, 32, (3, 14, 14), 3, 6)
    for y in range(28, 32):
        run(y, 24 - (y - 28) * 2, 24, (4, 16, 15), 25, 6)
    for x in [10, 14]:
        run(23, x, x + 1, (21, 11, 4), 47, 7)
        run(24, x, x + 1, (21, 11, 4), 47, 7)
        tile(x, 25, (24, 14, 6), 47, 9)
        tile(x + 1, 25, (24, 14, 6), 69, 9)
        tile(x - 1, 25, (17, 10, 6), 94, 7)

    # Curved silhouette. Softened corners use rotated, distinct learned ramps.
    body = [
        (11, 16),
        (9, 17),
        (8, 18),
        (8, 18),
        (7, 18),
        (7, 18),
        (7, 18),
        (7, 18),
        (6, 18),
        (6, 18),
        (5, 19),
        (5, 19),
        (5, 19),
        (5, 19),
        (5, 19),
        (5, 18),
        (6, 18),
        (6, 17),
        (7, 16),
        (8, 15),
    ]
    for y, (l, r) in enumerate(body, 4):
        run(y, l, r, navy, 72, 2)
        if y < 15:
            tile(l, y, (4, 7, 11), 47, 6)
    run(4, 11, 16, (4, 6, 10), 162, 6)
    tile(10, 4, (12, 17, 17), 234, 13)
    tile(9, 5, (7, 11, 13), 164, 13)
    tile(8, 6, (10, 15, 16), 234, 13)
    tile(7, 8, (6, 10, 13), 164, 13)
    tile(16, 4, (10, 16, 16), 26, 13)
    for y in (22, 23):
        run(y, 7, 10, (24, 5, 4), 3, 6)
    # Cream cheek and throat.
    cheek = [
        (12, 16),
        (11, 17),
        (10, 17),
        (10, 17),
        (10, 17),
        (10, 17),
        (11, 18),
        (12, 18),
        (13, 18),
        (14, 18),
        (15, 18),
        (16, 17),
    ]
    for y, (l, r) in enumerate(cheek, 6):
        run(y, l, r, (31, 30, 24), 72, 2)
        tile(l, y, (26, 25, 20), 140, 10)
    tile(11, 6, (14, 14, 13), 244, 14)
    tile(10, 7, (15, 15, 13), 244, 14)
    for i in range(6):
        tile(10 + i, 12 + i, (15, 15, 13), 26, 15)
    tile(17, 16, (15, 15, 13), 234, 15)
    # Ring of saturated cyan around the pupil, with a single sharp glint.
    cyan = (3, 19, 23)
    gold = (31, 20, 3)
    for x in [12, 13]:
        tile(x, 7, gold, 162, 8)
        tile(x, 10, gold, 58, 8)
    for y in [8, 9]:
        tile(11, y, cyan, 47, 9)
        tile(14, y, cyan, 6, 9)
    for x, y, k in [(11, 7, 234), (14, 7, 26), (11, 10, 3), (14, 10, 73)]:
        tile(x, y, (25, 23, 13), k, 11)
    tile(12, 8, (8, 9, 10), 164, 12, 130, 9)
    tile(13, 8, (4, 6, 8), 68, 8)
    tile(12, 9, (4, 6, 8), 13, 9)
    tile(13, 9, (4, 6, 8), 127, 9)
    # Oversized bill with long warm highlight, curved dark tip and a seam.
    yellow = (31, 23, 3)
    orange = (31, 14, 1)
    red = (28, 6, 3)
    run(5, 17, 24, yellow, 162, 8)
    run(6, 16, 25, yellow, 72, 5)
    run(7, 16, 26, (31, 19, 2), 72, 4)
    run(8, 16, 27, (31, 16, 1), 72, 4)
    run(9, 16, 28, orange, 10, 9)
    run(10, 16, 26, (29, 10, 2), 216, 10)
    run(11, 16, 23, red, 10, 6)
    for y, lo, hi in [
        (5, 24, 25),
        (6, 25, 27),
        (7, 26, 28),
        (8, 27, 29),
        (9, 27, 29),
        (10, 26, 29),
        (11, 27, 29),
        (12, 28, 29),
    ]:
        run(y, lo, hi, navy, 25, 4)
        tile(hi - 1, y, (8, 13, 16), 26, 12)
    run(10, 23, 26, (27, 6, 2), 216, 10)
    run(11, 23, 26, (25, 6, 3), 10, 8)
    # Wing with a sweeping blue-green shoulder and nested flight feathers.
    for j, (start, end) in enumerate(
        [
            (8, 11),
            (7, 12),
            (6, 13),
            (6, 14),
            (5, 14),
            (5, 14),
            (5, 13),
            (5, 12),
            (5, 11),
            (5, 9),
        ]
    ):
        y = 12 + j
        run(y, start, end, (3, 6, 10), 25, 4)
        tile(start, y, (3, 9, 13), 47, 7)
    for j, (start, end) in enumerate([(8, 11), (7, 12), (6, 13), (6, 12), (6, 11)]):
        run(12 + j, start, end, (3, 12 - j, 16 - j), 25, 5)
    for k in range(3):
        for j in range(5 - k):
            tile(10 + k - j, 15 + k + j, (3, 10 - k, 13 - k), 25, 7)
    for j in range(4):
        tile(10 - j, 13 + j, (3, 16, 18), 25, 8)

    # Hook-like end and a long taper to the lower mandible.
    tile(24, 5, (19, 19, 11), 3, 10)
    tile(25, 6, (13, 10, 5), 3, 13)
    tile(26, 7, (13, 9, 4), 3, 13)
    for y in (9, 10, 11):
        tile(28, y, (2, 4, 7), 71, 6)
    tile(27, 11, (8, 11, 11), 13, 13)
    tile(26, 11, (13, 9, 7), 13, 12)
    tile(25, 11, (26, 15, 11), 127, 11)
    tile(24, 11, (25, 9, 6), 58, 8)
    for y in range(6, 12):
        tile(16, y, (15, 9, 3), 0, 12)
    tile(17, 6, (26, 19, 3), 41, 8)
    tile(17, 9, (29, 13, 2), 10, 11)
    for x in range(18, 24):
        tile(x, 6, (31, 26, 7), 72, 6)
    # Crescent on the shoulder and crisp wing tips.
    tile(18, 19, (11, 16, 17), 73, 13)
    for j in range(4):
        tile(17 - j, 20 + j, (12, 18, 18), 73, 14)
    tile(1, 30, (10, 16, 16), 234, 13)
    tile(2, 28, (10, 16, 16), 234, 13)
    tile(5, 28, (11, 16, 16), 73, 13)
    tile(4, 29, (11, 16, 16), 73, 13)
    tile(3, 30, (11, 16, 16), 73, 13)
    for x, y in [(9, 14), (8, 15), (7, 16), (6, 17)]:
        tile(x, y, (4, 15, 17), 45, 6)
    tile(13, 15, (4, 8, 12), 119, 6)
    # Opposing fern in the left margin.
    for y, r in [
        (15, 1),
        (16, 2),
        (17, 3),
        (18, 3),
        (19, 3),
        (20, 3),
        (21, 2),
        (22, 1),
    ]:
        run(y, 0, r, (5, 18, 15), 119, 5)
    for j in range(3):
        tile(j, 16 + j, (8, 22, 17), 119, 6)
    for j in range(3):
        tile(j, 20 - j, (3, 13, 13), 3, 6)
    # Etched corners and the downturned end of the beak.
    tile(28, 12, (11, 16, 17), 73, 13)
    tile(27, 12, (16, 21, 21), 23, 12)
    tile(6, 14, (4, 8, 12), 47, 6)
    tile(5, 14, (14, 20, 19), 46, 12)
    tile(5, 15, (9, 16, 17), 234, 12)
    tile(5, 16, (4, 11, 15), 47, 6)
    tile(6, 12, (11, 17, 17), 234, 13)
    tile(17, 12, (28, 28, 22), 23, 7)
    tile(9, 21, (3, 5, 8), 10, 5)
    tile(16, 17, (7, 9, 11), 164, 11)
    tile(17, 17, (3, 5, 8), 71, 5)
    tile(8, 5, (13, 20, 20), 46, 12)
    tile(10, 5, (4, 6, 9), 162, 6)
    tile(9, 4, (15, 21, 21), 46, 10)
    tile(8, 7, (3, 6, 10), 47, 6)
    tile(7, 7, (13, 20, 19), 46, 11)
    tile(6, 11, (14, 21, 19), 46, 11)
    tile(5, 13, (16, 23, 21), 46, 10)
    tile(7, 12, (4, 10, 14), 72, 6)
    tile(28, 8, (12, 18, 19), 26, 13)
    tile(18, 13, (14, 21, 20), 165, 11)
    tile(17, 13, (27, 28, 22), 6, 6)
    tile(18, 14, (8, 13, 14), 26, 12)
    # The side shoot becomes the end of the bough. One broad leaf uses a
    # single 32 px parent pattern, with smaller leaves to break up the outline.
    for x in [21, 22, 23]:
        tile(x, 26, (10, 15, 12), 73, 8)
    for x in [22, 23]:
        tile(x, 25, (9, 14, 11), 73, 7)
    tile(23, 24, (9, 15, 12), 3, 7)
    tile(23, 23, (12, 8, 5), 3, 8)
    # Assemble directly into the learned four-level tree. Empty subtrees
    # are sky tiles. Their ramp gets the first four dyadic shades.
    grids = [np.zeros((32 >> j, 32 >> j, 8), int) for j in range(4)]

    def place(x, y, j):
        w = 1 << j
        a = grids[j][y // w, x // w]
        if j == 3 and (x, y) == (24, 24):
            a[:6] = [1, 7, 18, 17, 222, 9]
        elif j == 1 and y == 6 and x in (18, 20, 22):
            a[:6] = [1, 31, 22, 4, 51, 9]
        elif j == 1 and y == 8 and x == 8:
            a[:6] = [1, 3, 5, 9, 235, 4]
        elif j == 0 and (x, y) in cells:
            tint, *shape = cells[x, y]
            a[: 4 + len(shape)] = [len(shape) // 2, *tint, *shape]
        elif any((u, v) in cells for u in range(x, x + w) for v in range(y, y + w)):
            a[0] = -1
            for k in range(4):
                place(x + k % 2 * (w // 2), y + k // 2 * (w // 2), j - 1)
        else:
            rise = min(7, round((y + w / 2) / 4))
            a[:6] = [
                1,
                15 + rise,
                24 + rise,
                22 + rise,
                [101, 235, 86, 117][j],
                [1, 1, 2, 5][j],
            ]

    for y in range(0, 32, 8):
        for x in range(0, 32, 8):
            place(x, y, 3)
    return encode_tree(grids, 3)
