"""01 • Narrow fashion portrait seen through ribbed glass."""

import math

import numpy as np

from dream_sample.paint import Paint
from tabby.program import apply, poly, transform

from .faces import ROSE, face, frame, swept


def make():
    p = Paint()
    p.group("studio")
    for x in range(-5, 261, 8):
        p.box(
            x,
            -4,
            x + 8,
            260,
            "65727a",
            dx=-39,
            dy=-53,
            grain=[3, 0.42, 90, 2.8],
            light=[
                (155, 46, 42, 66, 47),
                (x + 1, 128, 0.38, 360, 46),
                (x + 7.1, 115, 0.45, 220, -27),
            ],
        )
    p.group("model", 128, 154)
    p.group("ponytail", 129, 70, "model")
    p.soft(
        [
            (102, 73),
            (107, 57),
            (129, 48),
            (150, 62),
            (154, 87),
            (148, 114),
            (117, 135),
            (100, 113),
        ],
        "1e1c23",
        dy=-24,
        dx=15,
    )
    p.group("neck", 128, 112, "model")
    p.soft(
        [
            (117, 88),
            (139, 89),
            (140, 109),
            (159, 119),
            (125, 172),
            (103, 118),
            (116, 106),
        ],
        "d79071",
        light=[(130, 101, 14, 9, -70)],
        dx=-40,
        dy=30,
    )
    p.group("top", 127, 167, "model")
    p.soft(
        [
            (82, 135),
            (107, 114),
            (124, 153),
            (149, 114),
            (176, 137),
            (165, 266),
            (86, 266),
        ],
        "191821",
        dx=21,
        dy=-19,
    )
    p.group("jacket", 128, 160, "model")
    for s in [-1, 1]:

        def chain(coords, s=s):
            return [(128 + s * x, y) for x, y in coords]

        def seam(coords, width, c):
            p.line(chain(coords), width, c, taper=0.54, grain=1)

        p.group("sleeve_" + str(s), 128 + s * 42, 132, "jacket")
        p.soft(
            chain(
                [
                    (29, 116),
                    (48, 119),
                    (60, 134),
                    (65, 168),
                    (68, 207),
                    (64, 222),
                    (72, 252),
                    (73, 264),
                    (43, 265),
                    (40, 217),
                    (38, 184),
                    (30, 149),
                ]
            ),
            "871326",
            dx=s * 64,
            dy=-33,
            rounding=(-198, 23, 44),
            light=[
                (128 + s * 54, 148, 3, 23, [89, 48, 34]),
                (128 + s * 61, 193, 7, 17, 32),
                (128 + s * 48, 210, 8, 9, -39),
            ],
        )
        for j in range(5):
            seam([(41, 185 + j * 8), (48, 190 + j * 6), (64, 180 + j * 9)], 2, "540f21")
            seam(
                [(43, 184 + j * 8), (49, 187 + j * 6), (62, 180 + j * 9)],
                0.74,
                "db5f56",
            )
        p.group("leather_" + str(s), 128 + s * 28, 124, "jacket")
        p.soft(
            chain(
                [
                    (9, 125),
                    (17, 107),
                    (46, 118),
                    (40, 143),
                    (42, 171),
                    (39, 212),
                    (46, 248),
                    (43, 260),
                    (1, 261),
                    (3, 218),
                    (4, 174),
                ]
            ),
            "ab1a29",
            dx=-s * 49,
            dy=-41,
            rounding=(-154, 15, -46),
            grain=[4, 0.4, 74, 1.8],
            light=[
                (128 + s * 32, 134, 4, 22, [91, 43, 51]),
                (128 + s * 23, 162, 6, 38, [47, 16, 19]),
                (128 + s * 9, 198, 1.8, 52, 38),
                (128 + s * 39, 178, 4, 27, -44),
                (128 + s * 28, 219, 3, 26, s * 19, -32),
                (128 + s * 31, 224, 1.4, 25, s * 19, 38),
            ],
        )
        seam([(38, 117), (27, 151), (48, 166), (37, 218)], 1.3, "5c0d1e")
        seam([(42, 123), (34, 139), (37, 152)], 1.24, "eb7465")
        seam([(18, 182), (14, 206), (19, 232)], 1.1, "db4a43")
        seam([(34, 188), (28, 194), (16, 203)], 3.1, "4a1424")
        seam([(34, 190), (28, 196), (16, 205)], 1.3, "d75248")
        seam([(13, 114), (4, 154), (4, 251)], 2.1, "380d1a")
        for i in range(34):
            y = 163 + i * 2.58
            x = 4 + 3.3 * ((y - 251) / 88) ** 2
            seam([(x - 0.8, y), (x + 0.9, y)], 0.65, "f6cb9d")
        p.group("lapel_" + str(s), 128 + s * 18, 114, "jacket")
        p.shape(
            chain(
                [
                    (10, 100),
                    (24, 107),
                    (32, 124),
                    (20, 127),
                    (30, 131),
                    (4, 167),
                    (11, 125),
                ]
            ),
            "590c1e",
        )
        p.shape(
            chain([(11, 101), (23, 108), (30, 121), (16, 124), (7, 148), (11, 119)]),
            "ac1621",
            dx=-s * 76,
            dy=27,
        )
        p.shape(chain([(16, 124), (28, 130), (5, 162)]), "b72b2d", dx=s * 84, dy=68)
        seam([(7, 153), (13, 123), (24, 109)], 1.2, "ffa389")
        seam([(6, 160), (17, 143), (27, 130)], 0.86, "ff9371")
        p.oval(128 + s * 22, 132, 1.34, 1.33, "eec995", dy=-113)
    frame(p, "head", "model", 128, 78, 0.548, -3)
    face(p, "head", ROSE, "2a1a22", "537060", -0.2, 0.93, 51)
    swept(p, "head", "1d1921", 3, 8)
    p.active = "head"
    p.oval(42, 16, 1.94, 3.1, "ffc887", dy=-53)
    # Refraction is represented directly in the object boundaries, in each
    # object's own coordinates. No second image or transparency is involved.
    for obj in p.surfaces.values():
        if obj["parent"] == "studio":
            continue
        mat = transform(obj["parent"], p.groups)
        points = apply(mat, poly(obj))
        lo, hi = points[:, 0].min(), points[:, 0].max()
        if hi - lo < 1.4:
            continue
        dense = []
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            dense.extend(
                np.linspace(a, b, max(1, math.ceil(abs(a[0] - b[0]))), endpoint=False)
            )
        v = np.asarray(dense)
        x = v[:, 0].copy()
        v[:, 0] += np.sin((x - 3) * math.tau / 8) * (
            0.11 + 0.92 * np.minimum(1, np.abs(x - 130) / 32)
        )
        if hi - lo > 6 and np.ptp(v[:, 1]) > 8:
            inv = np.linalg.inv(mat)
            a = math.degrees(math.atan2(inv[1, 0], inv[0, 0]))
            for j in range(3, 260, 8):
                if j < lo - 1 or j > hi + 1:
                    continue
                strength = 0.12 + 0.88 * min(1, abs(j - 128) / 27)
                for lobe, offset, width, level in [
                    ("edge", 0.8, 0.42, 69),
                    ("shade", -0.66, 0.61, -43),
                    ("soft", 2.35, 1.12, 17),
                ]:
                    axis = inv @ [j + offset, 116, 1]
                    key = f"flute_{j}_{lobe}"
                    obj.setdefault("light", {})[key] = [
                        round(float(axis[0]), 3),
                        round(float(axis[1]), 3),
                        width * inv[0, 0],
                        312,
                        a,
                    ]
                    obj["tone"][key] = [round(strength * level, 2)] * 3
        obj["smooth"] = False
        obj["outline"] = apply(np.linalg.inv(mat), v).round(3).ravel().tolist()
    p.group("glass")
    for x in range(3, 260, 8):
        strength = min(1, abs(x - 128) / 34)
        p.group("rib_" + str(x), x, 128, "glass")
        if strength < 0.52:
            continue
        p.box(x + 0.39, -2, x + 0.44 + 0.13 * strength, 259, "efe5da", dy=-107, grain=0)
        if strength > 0.56:
            p.box(x - 1.1, -2, x - 0.94, 259, "a4b4be", dy=-92, grain=2)
            y = p.r.uniform(-60, 163)
            p.line(
                [(x + 1.4, y), (x + 1.4, y + 85)], 0.7, "eeeade", taper=0.92, grain=0
            )
    return p.data(), {"groups/head/turn_deg": 9}
