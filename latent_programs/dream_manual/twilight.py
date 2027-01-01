"""03 • A stair-stepped keep on a river beneath two ringed planets."""

import itertools
import math

from dream_sample.paint import Paint, blend


def make():
    p = Paint()

    def box(x, y, u, v, c):
        p.box(x, y, u, v, c, grain=0)

    def stair(points):
        line = [points[0]]
        for (x, y), (a, b) in itertools.pairwise(points):
            n = max(1, math.ceil(max(abs(a - x), abs(b - y)) / 2))
            for i in range(1, n + 1):
                xx = x + round((a - x) * i / n / 2) * 2
                yy = y + round((b - y) * i / n / 2) * 2
                line.extend([(xx, line[-1][1]), (xx, yy)])
        return line

    def plane(points, c):
        line = stair(points)
        line.extend([(line[-1][0], 260), (line[0][0], 260)])
        p.shape(line, c, grain=0)

    def disk(x, y, r, c, **k):
        right = [
            (x + round(math.sqrt(max(0, r * r - (h + 1) ** 2)) / 2) * 2, y + h)
            for h in range(-r, r, 2)
        ]
        outline = []
        for xx, yy in right:
            outline.extend([(xx, yy), (xx, yy + 2)])
        p.shape(
            outline + [(2 * x - xx, yy) for xx, yy in outline[::-1]], c, grain=0, **k
        )

    p.group("firmament")
    box(-2, -2, 260, 260, "285289")
    for j in range(24):
        box(-2, j * 6, 260, j * 6 + 6, blend("183a80", "a1e7ed", j / 23))
    for _ in range(68):
        x, y = p.r.randrange(0, 256, 2), p.r.randrange(0, 90, 2)
        box(x, y, x + 1, y + 1, "ffffdc")
        if p.r.random() < 0.14:
            box(x - 2, y, x + 3, y + 1, "ffebbe")
            box(x, y - 2, x + 1, y + 3, "fff7e6")

    def planet(name, x, y, r, palette, angle):
        p.group(name, x, y, angle=angle)
        ring, pole, light, dark, shade = palette

        def arc(s):
            for j in range(-r - 10, r + 10, 2):
                v = y + s * round(4 * math.sqrt(max(0, 1 - (j / (r + 10)) ** 2))) * 2
                box(x + j, v, x + j + 2, v + 2, ring)

        arc(-1)
        disk(x, y, r, dark, to=shade, dx=-50)
        for h in range(-r + 2, r - 2, 2):
            w = round(math.sqrt(max(0, r * r - (h + 0.8) ** 2)) / 2) * 2
            end = x + round(w * (0.16 - h / r * 0.3) / 2) * 2
            c = p.r.choice([pole, light, light, dark]) if abs(h) >= 6 else light
            box(x - w, y + h, end, y + h + 2, c)
            if w >= 6:
                box(end, y + h, x + w - 2, y + h + 2, blend(c, shade, 0.63))
        arc(1)

    planet(
        "ochre_planet",
        54,
        40,
        26,
        ["ffdfa1", "ec9167", "ffbf75", "c8635c", "46295c"],
        14,
    )
    planet(
        "ice_planet",
        151,
        28,
        14,
        ["adbff3", "4e92c9", "9edfee", "3875b7", "293266"],
        22,
    )
    p.group("clouds")
    for x, y in [(0, 96), (49, 124), (116, 101), (239, 74), (222, 113), (-8, 69)]:
        for j, r in enumerate([6, 12, 18, 12, 8]):
            xx = x + (j - 2) * 12
            disk(xx, y - r + 4, r, "fff6cc", to="edc2ac")
        box(x - 28, y - 4, x + 33, y + 4, "ffe4ba")
        box(x - 35, y + 4, x + 41, y + 6, "fbe8c9")
        box(x - 24, y + 10, x + 27, y + 12, "fff4d8")
    p.group("valley")
    plane(
        [(-2, 102), (28, 122), (52, 110), (90, 140), (108, 124), (128, 138), (260, 86)],
        "73a5c6",
    )
    plane(
        [
            (-2, 118),
            (38, 140),
            (62, 128),
            (96, 148),
            (114, 142),
            (130, 144),
            (260, 108),
        ],
        "507392",
    )
    plane(
        [(-2, 120), (40, 142), (66, 138), (102, 154), (132, 146), (260, 112)], "2f576f"
    )
    p.group("river")
    p.box(-2, 154, 260, 260, "91e2e7", to="195486", grain=0)
    for i in range(165):
        x = p.r.randrange(-2, 256, 2)
        y = p.r.randrange(154, 256, 2)
        c = (
            p.r.choice(["fff4c6", "b2f9eb", "d5faf0"])
            if abs(x - 81) < p.r.randint(3, 42)
            else p.r.choice(["278ab2", "84c9d1", "3778a2"])
        )
        box(x, y, x + p.r.randint(1, 8) * 2, y + 1 + (i % 2), c)
    p.group("castle", 181, 174)

    def tower(k, x, b, w, h, spire):
        y = b - h
        p.group(k, x, b, "castle")
        box(x - w - 2, y - 2, x + w + 2, b, "382854")
        box(x - w, y, x + w, b, "cb8260")
        box(x - w, y, x + 2, b, "ffcd8b")
        box(x - w, y, x - w + 2, b, "fff2ac")
        box(x + w - 4, y, x + w, b, "83506a")
        for i in range(h // 4):
            a = p.r.randrange(-w, w - 2, 2)
            v = p.r.randrange(y, b, 2)
            box(x + a, v, x + a + 2, v + 2, "ae695a" if a > 0 else "e99864")
        for v in range(y + 8, b - 4, 16):
            box(x - 4, v, x, v + 8, "412c4b")
            box(x - 4, v, x - 2, v + 6, "171a42")
            box(x + 4, v + 2, x + 6, v + 8, "663d55")
        box(x - w - 4, y - 2, x + w + 4, y + 4, "453056")
        if spire:
            for j in range(w + 3):
                a = w + 3 - j
                v = y - 2 * j
                box(x - a - 1, v, x + a + 1, v + 2, "231e49")
                if a > 3:
                    box(x - a + 1, v, x, v + 2, "56558d")
                if a > 6:
                    box(x - a + 1, v, x - a + 3, v + 2, "8b8ac4")
            top = y - 2 * (w + 2)
            box(x - 1, top - 14, x + 1, top, "2a2346")
            box(x + 1, top - 14, x + 13, top - 10, "fc4c4c")
            box(x + 5, top - 10, x + 15, top - 8, "bd2651")
        else:
            box(x - w - 2, y - 2, x + w + 2, y + 2, "f3a969")
            for xx in range(x - w - 2, x + w + 2, 6):
                box(xx, y - 8, xx + 4, y, "56304a")
                box(xx, y - 6, xx + 4, y, "ffe79c")

    tower("keep", 182, 160, 16, 80, True)
    tower("watchtower", 208, 160, 10, 92, False)
    tower("east_spire", 228, 160, 8, 62, True)
    tower("west_spire", 158, 166, 8, 64, True)
    tower("great_hall", 188, 170, 14, 52, False)
    tower("left_bastion", 144, 178, 10, 44, False)
    tower("right_bastion", 228, 178, 12, 50, False)
    p.group("gatehouse", 186, 176, "castle")
    box(154, 136, 216, 176, "57354d")
    box(154, 142, 216, 176, "f3b477")
    for x in range(154, 216, 8):
        box(x, 132, x + 6, 140, "ffdd91")
        box(x + 4, 132, x + 6, 140, "c87856")
    for x in [162, 204]:
        box(x, 146, x + 4, 154, "3a2448")
    for r, c in [(14, "ffe6a4"), (10, "39233b"), (8, "191631")]:
        disk(186, 164, r, c)
        box(186 - r, 164, 186 + r, 178, c)
    p.group("reflected_cliff")
    for i in range(40):
        x = 106 + p.r.randrange(0, 144, 2)
        y = 196 + round((x - 112) * 0.26) + p.r.randrange(2, 18, 2)
        box(
            x,
            y,
            x + p.r.randrange(4, 18, 2),
            y + 2,
            p.r.choice(["354f69", "205576", "34395c"]),
        )
    p.group("promontory")
    plane(
        [
            (260, 152),
            (244, 162),
            (218, 170),
            (132, 170),
            (114, 192),
            (146, 204),
            (198, 210),
            (260, 232),
        ],
        "32304f",
    )
    for i in range(38):
        x = p.r.randrange(124, 256, 2)
        y = 192 + round((x - 124) * 0.21) + p.r.randint(-7, 1)
        box(
            x,
            y,
            x + p.r.randrange(2, 10, 2),
            y + p.r.randint(1, 7) * 2,
            p.r.choice(["715156", "40375a", "292a45"]),
        )
    points = [
        (260, 152),
        (244, 162),
        (218, 170),
        (132, 170),
        (114, 192),
        (146, 204),
        (198, 210),
        (260, 232),
    ]
    a = stair(points)
    p.shape(a + [(x, y + 5) for x, y in a[::-1]], "89b553", grain=0)
    p.shape(
        stair(
            [
                (116, 190),
                (134, 174),
                (244, 170),
                (260, 160),
                (260, 224),
                (204, 206),
                (150, 200),
                (116, 190),
            ]
        ),
        "4d8d5d",
        grain=0,
    )
    p.shape(
        stair(
            [
                (180, 174),
                (194, 174),
                (182, 186),
                (186, 192),
                (228, 208),
                (202, 204),
                (166, 194),
                (164, 188),
                (180, 174),
            ]
        ),
        "ffbd79",
        grain=0,
    )
    p.group("meadow")
    for i in range(64):
        x = p.r.randrange(132, 258, 2)
        y = p.r.randrange(178, 198, 2)
        if 162 < x < 198:
            continue
        box(x, y, x + 2, y + 2, p.r.choice(["ffe091", "153849", "e77950", "9ec75c"]))
    p.group("trees")
    for x, y, h in [
        (4, 166, 52),
        (16, 162, 40),
        (27, 158, 32),
        (39, 156, 21),
        (128, 184, 22),
        (242, 184, 35),
        (252, 188, 48),
        (231, 195, 22),
        (5, 262, 55),
        (20, 266, 34),
        (238, 258, 21),
        (252, 258, 33),
    ]:
        for j in range(3):
            top = y - h + j * h // 5
            w = round((h / 7) * (1 + j * 0.38))
            p.shape(
                stair(
                    [(x, top), (x + w, top + h // 2), (x - w, top + h // 2), (x, top)]
                ),
                "193b4d",
                grain=0,
            )
            p.shape(
                stair(
                    [(x, top), (x, top + h // 2 - 2), (x - w, top + h // 2), (x, top)]
                ),
                "398571",
                grain=0,
            )
    return p.data(), {"groups/ice_planet/shift": [-34, 7]}
