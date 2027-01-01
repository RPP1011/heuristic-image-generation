"""A wide mountain basin. The water, distant faces, trees and wildflowers share one view."""

import math

from .paint import Paint, blend


def lake(plan, seed):
    p = Paint(seed)
    r = p.r
    p.group("sky")
    p.box(
        -3,
        -3,
        259,
        259,
        "3783af",
        to="f8f3de",
        grain=5,
        light=[(195, 87, 73, 68, [66, 52, 24]), (46, 79, 58, 59, [22, 22, 10])],
    )
    for i in range(27):
        x = r.uniform(-20, 234)
        y = r.uniform(18, 88)
        w = r.uniform(11, 69)
        h = r.uniform(1.1, 7)
        p.soft(
            [
                (x, y),
                (x + w * 0.29, y - h * 0.48),
                (x + w * 0.45, y - h),
                (x + w * 0.61, y - h * 0.79),
                (x + w * 0.73, y - h * 0.35),
                (x + w, y - 0.4),
                (x + w * 0.77, y + 0.3),
            ],
            blend("fcf6db", "9dcadc", r.uniform(0.0, 0.69)),
            to="c5dfe2",
            grain=4,
        )
    p.group("basin")
    p.shape(
        [
            (-3, 110),
            (36, 78),
            (72, 105),
            (110, 84),
            (126, 95),
            (154, 78),
            (169, 82),
            (187, 70),
            (230, 89),
            (258, 79),
            (259, 145),
            (-3, 145),
        ],
        "829fba",
        to="d4e2da",
        grain=8,
    )
    peaks = [
        (-5, 95, 80, "406386"),
        (56, 64, 67, "3e6282"),
        (98, 93, 39, "557d98"),
        (146, 79, 60, "486983"),
        (179, 88, 52, "557b8d"),
        (222, 77, 59, "315474"),
        (259, 89, 36, "375f74"),
    ]
    for i, (x, y, w, col) in enumerate(peaks):
        p.group(f"massif_{i}", x, 125, "basin")
        base = 133
        h = base - y

        def pt(a, b, i=i, x=x, w=w, y=y, h=h):
            asymmetry = [-0.09, 0.05, 0.24, -0.17, 0.16, -0.32, 0.06][i]
            flank = a * (1 + asymmetry * (1 if a > 0 else -1))
            bend = 0.06 * math.sin(14 * a + i * 3) + 0.046 * math.sin(27 * a + 3 * i)
            return x + flank * w, y + (b + bend * (1 - b)) * h

        def rel(ps, pt=pt):
            return [pt(a, b) for a, b in ps]

        ridge = rel(
            [
                (-1, 1),
                (-0.69, 0.63),
                (-0.55, 0.57),
                (-0.48, 0.38),
                (-0.34, 0.31),
                (-0.25, 0.15),
                (-0.2, 0.21),
                (-0.08, 0.12),
                (0, 0),
                (0.12, 0.18),
                (0.18, 0.16),
                (0.34, 0.43),
                (0.48, 0.46),
                (0.59, 0.7),
                (0.75, 0.69),
                (1, 1),
            ]
        )
        p.shape(ridge, col, dx=-10, to="a2bec3", grain=[7, 0.5, 45, 2])
        p.shape(
            rel(
                [
                    (0, 0),
                    (0.12, 0.18),
                    (0.18, 0.16),
                    (0.34, 0.43),
                    (0.48, 0.46),
                    (0.59, 0.7),
                    (0.75, 0.69),
                    (1, 1),
                    (0.14, 1),
                    (0.24, 0.82),
                    (-0.05, 0.51),
                    (0.08, 0.54),
                    (-0.01, 0.33),
                    (0.06, 0.29),
                ]
            ),
            blend(col, "152940", 0.42),
            to=blend(col, "87abae", 0.57),
            grain=7,
        )
        for _ in range(9):
            a = r.uniform(-0.53, 0.32)
            b = abs(a) * 0.87 + r.uniform(0.16, 0.4)
            p.shape(
                rel(
                    [(a, b), (a + 0.06, b + 0.13), (a + 0.23, 1), (a + 0.04, b + 0.25)]
                ),
                blend(col, "eff4df", r.uniform(0.02, 0.34)),
                grain=6,
            )
        if plan["ice"]:
            highlights = [
                [
                    (-0.48, 0.38),
                    (-0.34, 0.31),
                    (-0.25, 0.15),
                    (-0.2, 0.21),
                    (-0.08, 0.12),
                    (0, 0),
                    (0.045, 0.23),
                    (-0.007, 0.15),
                    (-0.07, 0.3),
                    (-0.04, 0.19),
                    (-0.2, 0.39),
                    (-0.18, 0.29),
                    (-0.33, 0.44),
                    (-0.25, 0.24),
                ],
                [
                    (0, 0),
                    (0.12, 0.18),
                    (0.18, 0.16),
                    (0.34, 0.43),
                    (0.22, 0.38),
                    (0.16, 0.25),
                    (0.12, 0.29),
                    (0.11, 0.22),
                ],
                [
                    (-0.15, 0.43),
                    (-0.09, 0.36),
                    (-0.24, 0.66),
                    (-0.21, 0.52),
                    (-0.36, 0.67),
                ],
                [(-0.46, 0.46), (-0.39, 0.42), (-0.54, 0.61), (-0.67, 0.66)],
            ]
            for j, shape in enumerate(highlights):
                p.shape(
                    rel(shape),
                    "fff4da" if j == 0 else "dce4e4",
                    to="d7eff0" if j == 0 else "88a8c2",
                    grain=5,
                )
            for j in range(12):
                u = r.uniform(-0.4, 0.22)
                v = abs(u) * 0.85 + r.uniform(0.14, 0.29)
                p.line(
                    [pt(u, v), pt(u - 0.035, v + 0.09), pt(u - 0.099, v + 0.17)],
                    r.uniform(0.3, 1.2),
                    "c0d8df",
                    taper=0.91,
                )
    p.group("water")
    p.box(
        -2,
        126,
        259,
        259,
        "81dad9" if plan["turquoise"] else "5380a3",
        to="03495d",
        grain=[5, 0.43, 0, 17],
        light=[
            (147, 148, 66, 25, [10, 42, 30]),
            (28, 162, 45, 42, [-66, -81, -61]),
            (240, 138, 48, 40, [-71, -54, -40]),
        ],
    )
    for i, (x, y, w, col) in enumerate(peaks):
        p.shape(
            [
                (x - 0.6 * w, 126),
                (x + 0.56 * w, 126),
                (x + 0.28 * w, 132),
                (x + 0.21 * w, 137),
                (x + 0.13 * w, 135),
                (x + 0.01 * w, 145),
                (x - 0.18 * w, 139),
                (x - 0.21 * w, 141),
            ],
            blend(col, "6acbcc", 0.45),
            to="6fced0",
            grain=[6, 0.4, 0, 22],
        )
    for s in [1, -1]:
        p.group("east" if s < 0 else "west", 128, 128, "basin")

        def pos(u, v, side=s):
            return (u if side > 0 else 256 - u, v)

        for j in range(3):
            k = (137 - j * 32) * (1 if s < 0 else 0.86)
            y = 128 + 5 * j + (3 if s < 0 else 0)
            h = (27 + 11 * j) * (1 if s < 0 else 0.86)
            top = []
            for step in range(19):
                u = step / 18
                a = -3 + (k + 3) * u
                v = y - h * (1 - u) ** 1.21 - (1 - u) * r.uniform(-4, 4) - 1.1
                top.append(pos(a, v))
            p.shape(
                top + [pos(k + 1, y), pos(-3, y)],
                ["5e9090", "2b6d70", "10404a"][j],
                to=["4e7888", "21505e", "122f36"][j],
                grain=[7, 0.58, 82, 3],
            )
            p.shape(
                [
                    pos(-4, y),
                    pos(k, y),
                    pos(k * 0.82, y + 2),
                    pos(k * 0.88, y + 2.6),
                    pos(k * 0.52, y + 5),
                    pos(k * 0.59, y + 6),
                    pos(k * 0.29, y + 11),
                    pos(-4, y + 17),
                ],
                ["457a80", "205b69", "123e4b"][j],
                to="358c8f",
                grain=[7, 0.7, 0, 15],
            )
            p.line([pos(-1, y), pos(k, y)], 0.64, "9ba995")
            if j == 2:
                for z in range(50):
                    u = r.uniform(0, 0.99)
                    x = k * u
                    v = y - h * (1 - u) ** 1.21 + 3
                    ht = (1.6 + 10 * (1 - u)) * r.uniform(0.48, 1.23)

                    def a(dx, dy, x=x, v=v, ht=ht, pos=pos):
                        return pos(x + dx * ht, v + dy * ht)

                    p.shape(
                        [
                            a(0, -1),
                            a(0.15, -0.4),
                            a(0.09, -0.41),
                            a(0.25, -0.02),
                            a(0.12, -0.06),
                            a(0.26, 0.1),
                            a(-0.22, 0.14),
                            a(-0.1, -0.17),
                            a(-0.2, -0.12),
                            a(-0.06, -0.54),
                            a(-0.1, -0.51),
                        ],
                        r.choice(["153d40", "204c46", "2e6050", "113238"]),
                        grain=6,
                    )
    p.active = "water"
    for i in range(128):
        x = r.uniform(0, 256)
        y = r.uniform(132, 201)
        w = r.uniform(1, 23)
        shade = r.choice(["4eabab", "359aa4", "aadcd3", "c8ede0", "41979f"])
        p.line([(x, y), (x + w, y - 0.12)], r.uniform(0.1, 0.64), shade, taper=0.4)
    p.group("shore")

    def foreground(x):
        return 188 + 7 * math.sin(x / 24) - 16 * math.cos(x / 37)

    border = [(x, foreground(x) + r.uniform(-3, 3)) for x in range(-4, 265, 5)]
    p.shape(
        border + [(261, 260), (-3, 260)], "647644", to="132b28", grain=[10, 0.5, 79, 3]
    )
    for i in range(22):
        x = r.uniform(-2, 257)
        y = foreground(x) + r.uniform(-5, 3)
        w = r.uniform(4, 16)
        h = r.uniform(2, 9)
        p.shape(
            [
                (x - w, y),
                (x - w * 0.7, y - h * 0.5),
                (x + w * 0.15, y - h),
                (x + w * 0.7, y - h * 0.66),
                (x + w, y + 1),
                (x - w * 0.6, y + 2),
            ],
            "91897a",
            to="3e4a49",
            grain=7,
        )
        p.shape(
            [
                (x - w, y),
                (x - w * 0.7, y - h * 0.5),
                (x + w * 0.15, y - h),
                (x + 0.15 * w, y - h * 0.7),
            ],
            "c0b9a2",
        )
    if plan["flowers"]:
        for i in range(116):
            x = r.uniform(0, 256)
            y = r.uniform(foreground(x), 265)
            h = r.uniform(8, 42)
            w = r.uniform(-13, 14)
            p.line(
                [(x, y), (x + w * 0.2, y - h * 0.44), (x + w, y - h)],
                (r.uniform(1, 5), 0.05),
                r.choice(["5a802f", "90a547", "355941", "42652b", "c9b549"]),
                grain=5,
            )
        for j in range(45):
            x = r.uniform(0, 256)
            y = r.uniform(foreground(x) + 6, 250)
            h = r.uniform(12, 43)
            xx = x + r.uniform(-11, 11)
            p.group("wildflower_" + str(j), x, y, "shore")
            p.line([(x, y), (x, y - h * 0.6), (xx, y - h)], (0.9, 0.35), "82a142")
            sz = r.uniform(2, 5)
            if j % 4 == 1:
                for k in range(8):
                    p.oval(
                        xx + math.sin(k * 4) * k * 0.23,
                        y - h + k * 1.65,
                        0.8 + k * 0.2,
                        1.2,
                        blend("e7c4fb", "584491", k / 8),
                        grain=3,
                    )
            else:
                shade = r.choice(["ffd049", "fff5d6", "ff8355", "ffd049", "fff2d3"])
                for k in range(6):
                    a = k * math.pi / 3
                    p.oval(
                        xx + sz * 0.62 * math.cos(a),
                        y - h + sz * 0.45 * math.sin(a),
                        sz * 0.6,
                        sz * 0.31,
                        shade,
                        k * 60,
                        dy=-24,
                    )
                p.oval(xx, y - h, sz * 0.37, sz * 0.24, "ffb126", to="a24017")
    return p.data()
