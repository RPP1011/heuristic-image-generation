"""A sailboat drawn directly in the learned vocabulary at constant RGB."""

import numpy as np

from vocabulary import encode_tree

BASE = (1, 4, 7)


def program():
    """Return an ordinary 128px quadtree stream for the joint decoder.

    This experiment relies on clipping. The base is close to black, so bright
    stripes survive better than the dark sides of these zero-mean patterns.
    With the gains removed all leaves decode to the same dark blue.
    """
    return encode_tree(_scene(), 3)


def ids_only():
    """Use exactly two details with gain index 13 (69) in every 4px cell.

    Patterns 0 and 186 contain opposing vertical edges. Their sum retains
    some texture. Repeating a single ID makes the same edge stronger.
    """
    grids = _scene()
    for layer in grids[1:]:
        layer[..., 0] = -1
    for row in grids[0]:
        for cell in row:
            count, _, _, _, key, _, second, _ = cell
            if count == 0:
                key, second = 0, 186
            elif count == 1:
                second = key
            cell[:] = [2, *BASE, key, 13, second, 13]
    return encode_tree(grids, 3)


def _scene():
    # Each unit is one latent cell. No RGB cell, including the sky, changes base.
    grids = [np.zeros((32 >> j, 32 >> j, 8), dtype=int) for j in range(4)]
    for layer in grids:
        layer[..., 1:4] = BASE

    def stamp(x, y, k, g=15, k2=None, g2=0):
        for j in (1, 2, 3):
            grids[j][y >> j, x >> j, 0] = -1
        grids[0][y, x] = [1 + (k2 is not None), *BASE, k, g, k2 or 0, g2]

    def h(x, y, n, key=227, g=15):
        for i in range(n):
            stamp(x + i, y, key, g)

    def v(x, y, n, key=125, g=15):
        for i in range(n):
            stamp(x, y + i, key, g)

    # Mast, pennant and rigging.
    v(15, 2, 21, 125)
    h(16, 3, 3, 166, 15)
    h(16, 4, 2, 162, 15)
    stamp(18, 3, 166, 15, 162, 12)
    stamp(19, 3, 164, 15, 162, 13)
    # Horizontal bars (#166) and alternating columns (#43) hatch the sails.
    widths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 10, 10, 11, 11]
    accents = [14] * 5 + [12] * 3 + [10] * 2 + [13] * 5
    for i, n in enumerate(widths):
        y = 5 + i
        for j in range(n):
            stamp(14 - j, y, 166, 15, 166, accents[i])
        if i < 8:
            stamp(15 - n, y, 4, 15, 184, 15)
        elif i in (8, 10, 13):
            stamp(15 - n, y, 184, 15, 125, 14)
        elif i in (9, 11, 14):
            stamp(15 - n, y, 0, 15, 166, 13)
        else:
            stamp(15 - n, y, 140, 15, 166, 13)
    h(4, 20, 11, 162)
    stamp(4, 20, 0, 14, 162, 15)
    for i in range(13):
        y = 7 + i
        n = 1 + i * 3 // 4
        for j in range(n):
            stamp(17 + j, y, 43, 14, 43, 10)
        stamp(16 + n, y, 142, 15, 47, 13)
    h(17, 20, 10, 162)
    stamp(26, 20, 234, 15, 162, 12)
    # Hull, portholes and diagonal end caps.
    h(3, 22, 26, 227)
    h(4, 23, 24, 166, 15)
    for i in range(6, 26, 2):
        stamp(i, 23, 98, 13)
    h(5, 24, 22, 227, 15)
    for i in range(3):
        stamp(3 + i, 22 + i, 142, 15, 142, 13)
        stamp(28 - i, 22 + i, 4, 15, 4, 12)
    # Reflections
    for x, y, n, k, g in [
        (1, 25, 10, 58, 12),
        (13, 25, 8, 58, 12),
        (22, 25, 9, 58, 12),
        (4, 26, 9, 102, 13),
        (16, 26, 10, 102, 13),
        (8, 27, 5, 227, 12),
        (15, 27, 2, 227, 13),
        (18, 27, 4, 227, 13),
        (10, 28, 4, 87, 12),
        (16, 28, 4, 87, 11),
        (13, 29, 4, 162, 10),
    ]:
        h(x, y, n, k, g)
    h(5, 28, 3, 162, 8)
    h(22, 28, 3, 162, 8)
    # Stars
    for x, y, g in [
        (4, 5, 12),
        (6, 10, 12),
        (7, 3, 10),
        (10, 6, 11),
        (3, 12, 13),
        (3, 17, 9),
        (21, 8, 11),
        (28, 9, 13),
        (25, 12, 9),
        (28, 16, 13),
        (20, 2, 10),
    ]:
        stamp(x, y, 90, g)
    # A resting crescent.
    for x, y, key in [
        (24, 3, 184),
        (23, 4, 184),
        (23, 5, 0),
        (23, 6, 26),
        (24, 7, 26),
        (25, 7, 166),
        (26, 7, 164),
        (24, 4, 186),
        (24, 5, 186),
        (24, 6, 186),
        (25, 6, 58),
    ]:
        stamp(x, y, key, 15, key, 14)
    stamp(27, 6, 13, 15, 13, 13)
    stamp(26, 6, 118, 15, 58, 12)
    return grids
