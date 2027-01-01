"""02 • Thick ochre, ultramarine and viridian strokes in the evening light."""

import math

from dream_sample.paint import Paint, blend


def make():
    p = Paint()
    r = p.r

    def brush(pts, w, c, angle=12):
        p.line(pts, w, c, grain=[11, 0.42, angle, 5.6], taper=0.81)
        x, y = pts[0]
        a, b = pts[-1]
        scale = max(1, math.hypot(a - x, b - y))
        for f in [-0.21, 0.23]:
            path = [
                (xx + (b - y) / scale * w * f, yy - (a - x) / scale * w * f)
                for xx, yy in pts
            ]
            p.line(
                path,
                (w * 0.14, 0.12),
                blend(c, "fff6b1" if f > 0 else "151839", 0.23),
                taper=0.7,
                grain=3,
            )

    p.group("evening")
    p.box(-4, -4, 260, 258, "195983", to="ef9c53", grain=[11, 0.51, -12, 3.8])
    p.oval(172, 58, 41, 41, "f5ac47", to="ffe68a", grain=[13, 0.51, -10, 4])
    p.oval(172, 58, 31, 31, "ffe385", to="fffbd0", grain=[8, 0.42, -19, 3])
    for j in range(84):
        x, y = r.uniform(4, 236), r.uniform(0, 120)
        w = r.uniform(7, 54)
        near = math.hypot(x - 165, y - 56) < 48
        colors = (
            ["e97536", "ffce50", "ffeaa6", "fff5b8"]
            if near
            else ["2d819d", "217089", "74b4bd", "86c0af", "f5c36b"]
        )
        brush(
            [(x, y), (x + w * 0.45, y + r.uniform(-12, 6)), (x + w, y - 6)],
            r.uniform(1, 6),
            r.choice(colors),
            -16,
        )
    p.group("roofs")
    for x in range(6, 242, 24):
        y = r.uniform(64, 92)
        p.box(x, y, x + 24, 132, "386166", to="352b4b", grain=[9, 0.8, 79, 4])
        p.shape([(x - 3, y + 2), (x + 11, y - 15), (x + 27, y - 1)], "984332", grain=8)
        p.box(x + 6, y + 7, x + 12, y + 19, "fdd25d", grain=9)
    p.group("window")
    for x, w in [(-4, 32), (97, 12), (225, 35)]:
        p.box(x, -4, x + w, 190, "142842", dx=12, grain=[11, 0.47, 92, 5])
        p.box(x + 1, -4, x + w * 0.22, 174, "ee9e45", grain=[9, 0.6, 87, 3])
        p.box(x + w - 3, -3, x + w + 2, 174, "39667c", grain=[10, 0.74, 80, 4])
        for j in range(8):
            xx = r.uniform(x, x + w)
            y = r.uniform(-4, 94)
            brush(
                [(xx, y), (xx - 1, y + 48)],
                r.uniform(0.7, 3.2),
                r.choice(["956044", "154860", "446775"]),
                88,
            )
    p.shape(
        [(-4, 54), (260, 26), (260, 36), (-4, 64)],
        "1d394c",
        dy=28,
        grain=[9, 0.4, -7, 5],
    )
    brush([(-4, 53), (110, 42), (258, 24)], 3.4, "fbc467", -9)
    p.group("sill", 116, 174)
    p.shape(
        [(-4, 147), (260, 123), (260, 218), (-4, 251)],
        "d5793a",
        to="eab959",
        grain=[10, 0.49, -8, 7],
    )
    for i in range(42):
        x = r.uniform(-15, 250)
        y = r.uniform(154, 244) - x * 0.1
        brush(
            [(x, y), (x + 30, y - 3), (x + r.uniform(43, 120), y - 9)],
            r.uniform(1.2, 6),
            r.choice(["fdca69", "e68835", "fff39a", "985137", "5d4050"]),
            -6,
        )
    p.shape(
        [(-4, 244), (260, 208), (260, 266), (-4, 266)],
        "26455b",
        to="171b39",
        grain=[10, 0.5, -5, 4],
    )
    brush([(-7, 243), (129, 228), (259, 206)], 5, "793b37", -9)
    p.oval(131, 185, 100, 32, "21243b", -7, dy=-24, grain=[9, 0.47, -12, 6])
    p.group("cat", 129, 178)
    p.group("back", 145, 150, "cat")
    p.soft(
        [
            (49, 157),
            (62, 119),
            (112, 85),
            (162, 77),
            (197, 89),
            (222, 125),
            (222, 163),
            (196, 189),
            (134, 200),
            (72, 188),
        ],
        "3c2937",
        dx=-28,
        dy=-41,
        grain=[10, 0.41, 32, 4],
    )
    p.soft(
        [
            (55, 147),
            (88, 112),
            (132, 83),
            (170, 80),
            (197, 94),
            (215, 127),
            (211, 164),
            (175, 177),
            (129, 151),
        ],
        "cc5324",
        dx=-43,
        dy=-82,
        grain=[10, 0.41, 23, 3.6],
    )
    for j in range(24):
        x = 88 + j * 4.6
        y = 81 + (x - 150) ** 2 * 0.008
        brush(
            [(x - 6, y + 6), (x + 19, y + 9), (x + 24, y + 39)],
            r.uniform(3, 12),
            r.choice(["802a24", "d96b27", "fd9932", "e64c18", "74292b"]),
            54,
        )
    brush([(90, 105), (150, 51), (208, 94)], 6, "ffca54", 12)
    p.group("haunch", 171, 151, "back")
    p.oval(168, 144, 46, 39, "983521", -8, dy=-56, grain=[12, 0.58, 22, 3])
    for j in range(13):
        h = j * 1.25
        brush(
            [
                (129 + h, 144 + h),
                (132 + h, 103 + h * 0.3),
                (199 - h, 98 + h * 0.4),
                (207 - h, 144),
            ],
            r.uniform(3, 8),
            r.choice(["8b3426", "d5571d", "b43721", "ec872b", "73282b"]),
            -21,
        )
    for j in range(14):
        x = 150 + r.uniform(-6, 23)
        y = 132 + r.uniform(-9, 12)
        brush(
            [(x - 1, y + 15), (x + 7, y - 14), (x + 22, y + 5)],
            r.uniform(4, 9),
            r.choice(["c04d1c", "dc6721", "a73319", "ab3720"]),
            38,
        )
    p.group("paws", 87, 175, "cat")
    for x, y in [(114, 167), (65, 181)]:
        p.oval(x, y, 32, 14, "f3bf7d", -19, dy=-84, grain=[8, 0.5, 24, 3])
        for j in range(3):
            brush(
                [
                    (x - 16 + j * 6, y + 13),
                    (x - 18 + j * 6, y + 8),
                    (x - 23 + j * 6, y + 4),
                ],
                2,
                "904533",
            )
    p.group("face", 79, 138, "cat", -9)
    for s in [-1, 1]:
        x = 79 + 31 * s
        p.soft(
            [(x - 16 * s, 112), (x + 5 * s, 77), (x + 11 * s, 79), (x + 14 * s, 130)],
            "9b3e20",
            dy=-61,
            grain=[8, 0.32, 75, 3],
        )
        p.shape(
            [(x - 8 * s, 109), (x + 7 * s, 87), (x + 10 * s, 124)],
            "54213a",
            dx=-46,
            grain=[9, 0.48, 95, 4],
        )
        brush(
            [(x - 11 * s, 106), (x + 9 * s, 74), (x + 11 * s, 122)], 3.8, "ffac38", 76
        )
    p.soft(
        [
            (36, 128),
            (48, 110),
            (77, 99),
            (110, 109),
            (124, 138),
            (116, 158),
            (84, 177),
            (60, 173),
            (37, 156),
        ],
        "e77a26",
        dy=-84,
        dx=-29,
        rounding=(-111, -48, 54),
        grain=[9, 0.48, 75, 3],
    )
    for s in [-1, 1]:

        def a(u, v, s=s):
            return 79 + s * u, 140 + v

        p.soft(
            [a(0, -19), a(8, -1), a(33, 15), a(27, 24), a(12, 34), a(0, 37)],
            "fff0b7",
            dy=-78,
            grain=[9, 0.38, 32 * s, 4],
        )
        for j in range(4):
            brush(
                [a(8, 11 + 3 * j), a(24, 16 + 3 * j), a(34, 15 + j * 2)],
                3.6,
                "eabe78" if j % 2 else "fff3bf",
            )
        for j in range(3):
            brush(
                [a(40, -6 + j * 7), a(29, 0 + j * 5), a(21, j * 6)],
                4 - j * 0.5,
                "77302a",
            )
        for j in range(3):
            brush(
                [a(6 + j * 6, -38 + j * 2), a(6 + j * 3, -29), a(4 + j * 5, -20)],
                4.4,
                "7e2820",
                76,
            )
        brush([a(7, -5), a(15, -1), a(24, -3), a(29, -8)], 4.3, "2c1626")
        brush([a(9, -11), a(20, -6), a(26, -10)], 2, "ffbd46")
        for j in range(4):
            p.line(
                [a(12, 12 + j * 2.5), a(37, 7 + j * 4), a(60, 12 + j * 6)],
                (0.83, 0.1),
                "fff6c3",
                grain=0,
            )
        p.line([a(0, 13), a(3, 23), a(12, 20)], 1.1, "4f1d23", taper=0.62)
    p.soft([(72, 150), (84, 149), (86, 151), (79, 156)], "582138", dy=-41)
    p.oval(77, 151, 2.7, 1, "f29167")
    p.group("tail", 192, 166, "cat")
    p.soft(
        [
            (209, 129),
            (218, 155),
            (201, 182),
            (165, 202),
            (102, 211),
            (61, 204),
            (52, 195),
            (61, 184),
            (105, 183),
            (166, 169),
            (184, 149),
        ],
        "c05120",
        dy=-84,
        grain=[11, 0.5, -12, 4],
    )
    for i in range(14):
        t = i / 13
        x = 67 + 131 * t
        y = 194 - 32 * t**3
        brush(
            [(x - 8, y - 10), (x + 2, y), (x - 9 + t * 20, y + 10)],
            r.uniform(6, 14),
            "76272b" if i % 2 else "ed8525",
            74,
        )
    brush([(57, 191), (117, 178), (174, 189), (208, 138)], 6, "ffc153")
    brush([(59, 200), (138, 223), (208, 186), (216, 152)], 4, "4e2130")
    return p.data(), {"groups/face/turn_deg": 3}
