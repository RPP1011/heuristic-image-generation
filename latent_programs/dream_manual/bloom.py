"""08 • Backlit portrait with a foreground garden of cosmos and poppies."""

import math

from dream_sample.paint import Paint, blend

from .faces import PEACH, face, frame, strand, swept


def make():
    p = Paint()
    r = p.r
    p.group("garden")
    p.box(
        -4,
        -4,
        260,
        260,
        "204540",
        dx=-39,
        dy=-20,
        light=[
            (11, 36, 90, 65, [196, 160, 79]),
            (160, 2, 70, 83, [38, 45, 7]),
            (201, 194, 35, 60, [42, 67, 15]),
        ],
        grain=[4, 0.36, 40, 1.2],
    )
    for i in range(68):
        x = r.uniform(-6, 265)
        y = r.uniform(-8, 260)
        a = r.uniform(3, 13)
        p.oval(
            x,
            y,
            a,
            a,
            r.choice(["fbe2a7", "fff3c8", "c7cc7d", "899e68"])
            if x < 90
            else r.choice(["2e5e55", "385c4b", "7f9759", "325451"]),
            rounding=(-100, -80, 0),
            grain=3,
        )

    def stem(k, x, y, s, a, petals, c, d):
        frame(p, k, "world", x, y, s, a)
        p.line([(0, 0), (3, 45), (-14, 97), (-11, 172)], (1.2, 3.3), "626e2d")
        for j in range(3):
            v = j * 15 + 21
            side = 1 if j % 2 else -1
            p.soft(
                [
                    (-0.09 * v, v),
                    (side * 10, v - 12),
                    (side * 25, v - 17),
                    (side * 17, v - 4),
                ],
                "7f953d",
                to="254732",
                dx=-20,
            )
            p.line(
                [(side * 23, v - 16), (-0.09 * v, v + 2)], 0.85, "cfc76f", taper=0.86
            )
        p.group(k + "_bloom", 0, 0, k)
        for j in range(petals):
            t = math.tau * j / petals + r.uniform(-0.09, 0.09)
            w = 1.25 if petals <= 8 else 0.78
            f = r.uniform(0.84, 1.2)

            def tform(u, v, w=w, t=t, f=f):
                return (
                    u * w * math.cos(t) + v * f * math.sin(t),
                    0.92 * (u * w * math.sin(t) - v * f * math.cos(t)),
                )

            pts = [
                tform(u, v)
                for u, v in [
                    (-2, 0),
                    (-4, 7),
                    (-6, 15),
                    (-4, 19),
                    (-2, 18),
                    (1, 20),
                    (3, 18),
                    (5, 18),
                    (5, 12),
                    (2, 3),
                ]
            ]
            p.soft(
                pts,
                blend(c, d, 0.26),
                light=[
                    (0, 0, 7, 7, [-9, -52, -56]),
                    (*tform(2, 15), 5, 5, [28, 28, 20]),
                ],
                dx=-34,
                dy=-29,
                grain=[3, 0.3, math.degrees(t) + 90, 2.3],
            )
            p.line(
                [tform(0, 2), tform(-2, 7), tform(-1, 17)], 0.67, d, taper=0.95, grain=0
            )
        p.oval(0, 0, 5.5, 4.4, "813d26", dy=-68)
        for j in range(10):
            t = j * 2.4
            p.oval(
                4 * math.cos(t),
                3 * math.sin(t) - 1,
                0.94,
                1.15,
                r.choice(["e9912c", "ffce47", "ffc557", "ffeb98"]),
                grain=1,
            )

    ivory = ("fff7de", "eca785")
    rose = ("ffb5a4", "de4962")
    butter = ("ffdc72", "ba591e")
    stem("sunlit", 26, 48, 1.32, 6, 9, *ivory)
    stem("left_cosmos", 52, 89, 1.12, 19, 7, *rose)
    stem("right_poppy", 213, 65, 1.35, -32, 8, *rose)
    stem("back_gold", 248, 22, 0.65, -3, 11, *butter)
    frame(p, "figure", "world", 130, 111, 1.25, 0)
    p.group("hair_back", 0, -36, "figure")
    p.soft(
        [
            (-56, 14),
            (-49, -29),
            (-34, -58),
            (3, -69),
            (38, -60),
            (57, -34),
            (58, 8),
            (70, 60),
            (56, 96),
            (-47, 94),
            (-74, 60),
        ],
        "3f1f20",
        dx=-49,
        grain=[6, 0.35, 83, 3.9],
        light=[(-31, -55, 19, 11, [114, 75, 31]), (-47, 21, 12, 31, [94, 38, 13])],
    )
    p.group("shoulders", 2, 66, "figure")
    p.soft(
        [
            (-87, 135),
            (-73, 82),
            (-26, 56),
            (-20, 31),
            (22, 27),
            (27, 54),
            (70, 76),
            (82, 143),
        ],
        "e39671",
        dx=-47,
        dy=15,
        light=[
            (-12, 36, 27, 19, -83),
            (-34, 71, 19, 8, 32),
            (28, 66, 18, 7, -31),
            (11, 89, 27, 6, 18),
        ],
    )
    p.soft(
        [
            (-89, 124),
            (-66, 72),
            (-42, 64),
            (-34, 84),
            (0, 104),
            (42, 80),
            (49, 60),
            (69, 72),
            (83, 117),
        ],
        "faf1d1",
        dx=-54,
        dy=-29,
    )
    frame(p, "head", "figure", -2, -4, 1.06, -12)
    face(p, "head", PEACH, "341921", "825234", 0.44, 0.9, 54, closed=True)
    swept(p, "head", "44211d", -17, 4)
    for s in (-1, 1):
        p.group("lock_" + str(s), 39 * s, -29, "head")
        for j in range(7):
            u = s * (32 + 1.7 * j)
            strand(
                p,
                [
                    (u * 0.85, -45),
                    (u * 1.96, -2),
                    (u * 0.54, 16),
                    (u * 1.67, 64),
                    (u * 0.79, 91),
                ],
                9,
                "562920" if s < 0 else "341a20",
                5,
            )
        for j in range(4):
            u = s * (31 + 4 * j)
            p.line(
                [(u, -36), (u * 1.3, -12), (u * 0.67, 24), (u * 1.6, 61)],
                r.uniform(0.3, 1.6),
                "f0a051" if s < 0 else "ae5930",
                taper=0.87,
            )
    for spec in [
        ("poppy", 16, 135, 1.46, 12, 7, *rose),
        ("cosmos", 54, 150, 1.31, 20, 9, *ivory),
        ("coreopsis", 20, 201, 1.5, -6, 11, *butter),
        ("bright", 227, 102, 1.36, -26, 9, *ivory),
        ("gold", 199, 140, 0.79, -6, 10, *butter),
        ("side", 253, 158, 1.43, -20, 8, *rose),
        ("blush", 83, 198, 1.16, 16, 7, *rose),
        ("wild", 172, 216, 1.24, -9, 10, *ivory),
        ("daisy", 122, 229, 0.85, 19, 11, *ivory),
        ("low", 63, 246, 1.73, 22, 9, *ivory),
        ("charm", 219, 205, 1.48, -15, 7, *rose),
        ("edge", 247, 237, 1.2, -18, 8, *butter),
    ]:
        stem(*spec)
    return p.data(), {"groups/blush/shift": [18, -14]}
