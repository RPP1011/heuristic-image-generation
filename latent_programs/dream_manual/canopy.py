"""06 • Two red pandas in filtered light in the forest canopy."""

from dream_sample.paint import Paint

from .faces import frame


def make():
    p = Paint()
    r = p.r
    p.group("forest")
    p.box(
        -6,
        -6,
        262,
        262,
        "294c40",
        dx=37,
        dy=-28,
        light=[
            (132, 31, 52, 70, [157, 138, 76]),
            (220, 116, 43, 55, [124, 98, 34]),
            (45, 32, 58, 57, [-6, 18, 14]),
        ],
        grain=[3.7, 0.68, 68, 1.54],
    )
    for x in [22, 56, 87, 167, 201, 238]:
        w = r.randint(6, 13)
        p.shape(
            [(x, -4), (x + w, -3), (x + w - 17, 262), (x - 12, 260)],
            r.choice(["4b4b35", "495038", "26423a", "4c613d"]),
            dx=39,
            grain=[4, 0.6, 96, 17],
        )
    p.group("leaf_light")
    for i in range(134):
        x, y = r.uniform(-6, 261), r.uniform(-4, 241)
        a = r.uniform(1.4, 13)
        colors = (
            ["8b9a4a", "fff8b6", "dfd888", "aec46c", "b1b763", "f6d48f"]
            if abs(x - 136) < 95 and y < 131
            else ["546b3e", "365335", "455833", "749145", "274234"]
        )
        p.oval(x, y, a, a, r.choice(colors), rounding=(-71, -70, 0), grain=1)
    p.group("near_trunk")
    p.soft(
        [(-60, -19), (32, -30), (15, 65), (35, 156), (16, 270), (-20, 295)],
        "392c26",
        dx=51,
        grain=[6, 0.45, 86, 7],
    )
    for j in range(17):
        x = r.uniform(-6, 26)
        p.line(
            [(x, -4), (x - 20, 78), (x + 11, 118), (x, 235)],
            r.uniform(0.6, 4),
            r.choice(["5f452d", "443d29", "191d1d"]),
            grain=3,
            taper=0.84,
        )
    p.group("branch", 5, 134)
    p.soft(
        [
            (-23, 105),
            (37, 124),
            (96, 149),
            (180, 169),
            (290, 170),
            (280, 207),
            (194, 213),
            (122, 204),
            (60, 183),
            (-15, 162),
        ],
        "4e3b29",
        dy=-62,
        grain=[8, 0.61, 18, 5],
        light=[(100, 173, 39, 9, 14, 18)],
    )
    for i in range(45):
        x = r.uniform(-15, 251)
        y = 148 + 0.42 * x - 0.0008 * x * x + r.uniform(-9, 13)
        w = r.uniform(8, 33)
        p.line(
            [(x, y), (x + w * 0.4, y + 6), (x + w, y + w * (0.4 - 0.0015 * x))],
            r.uniform(0.7, 4),
            r.choice(["65422a", "473121", "9b6b45", "2c2421"]),
            grain=5,
            taper=0.98,
        )
    p.group("moss", 79, 149, "branch")
    for i in range(98):
        x = r.uniform(-8, 266)
        y = 115 + x * 0.43 - 0.00088 * x * x + r.uniform(-3, 13)
        p.oval(
            x,
            y,
            r.uniform(4, 13),
            r.uniform(2, 7),
            r.choice(["516328", "77912f", "94a637", "394328", "aeb94c"]),
            r.uniform(3, 20),
            dy=-46,
            grain=[9, 0.43, 84, 2],
        )
    # Left animal turns right, right animal turns left.
    for name, x, y, sc, a, side, sleep in [
        ("left", 87, 104, 0.89, -12, -1, True),
        ("right", 165, 121, 1.01, 8, 1, False),
    ]:
        frame(p, name, "world", x, y, sc, a)
        p.oval(29 * side, 46, 66, 10, "352820", side * 4, dy=-38, grain=4)
        if side > 0:
            p.group("tail", 50, 32, name)
            p.line(
                [(53, 30), (106, 30), (67, 94), (30, 128)],
                (29, 21),
                "a54123",
                taper=0.08,
                grain=[6, 0.48, -60, 2],
            )
            p.oval(31, 127, 10, 11, "6e311d")
            for j, (x0, y0, a0) in enumerate(
                [
                    (72, 45, 69),
                    (71, 62, 103),
                    (64, 80, 119),
                    (54, 98, 128),
                    (42, 114, 131),
                ]
            ):
                p.oval(
                    x0,
                    y0,
                    7,
                    13 - j * 0.53,
                    "6a2e20",
                    a0,
                    dx=-21,
                    grain=[6, 0.53, 74, 2.7],
                )
        p.group(name + "_body", 46 * side, 26, name)
        p.oval(
            side * 42,
            11,
            42,
            36,
            "a23b19",
            side * 14,
            dx=side * 53,
            dy=-56,
            rounding=(-192, -89, 0),
            grain=[7, 0.5, 46 * side, 2.9],
            light=[(side * 48, -12, 21, 8, [74, 51, 18])],
        )
        p.oval(
            18 * side,
            23,
            40,
            26,
            "261b1d",
            side * 13,
            dy=-38,
            grain=[6, 0.38, 43 * side, 2],
        )
        for j in range(32):
            x0 = r.uniform(30, 68)
            y0 = (x0 - 48) * 0.28 + r.uniform(-23, -5)
            p.line(
                [
                    (side * x0, y0),
                    (side * (x0 + 10), y0 + 3),
                    (side * (x0 + 11), y0 + 13),
                ],
                r.uniform(0.3, 1.22),
                r.choice(["982c19", "ad3616", "ef863c", "f0a564"]),
                taper=0.95,
                grain=3,
            )
        for j in [-1, 1]:
            u = side * 7 + 18 * j
            p.group(name + "_paw_" + str(j), u, 38, name)
            p.oval(u, 40, 14, 14, "2b2022", dy=-24, dx=-18, grain=4)
            for toe in range(3):
                z = u + (toe - 1) * 6
                p.oval(z, 49, 3.5, 4.5, "251a20", dy=-15)
                p.line([(z - 1, 48), (z, 52), (z - 1, 55)], (1.25, 0.24), "be9b78")
        frame(p, name + "_head", name, 0, 0, 1, 3 if sleep else -3)
        for s in [-1, 1]:
            p.soft(
                [
                    (18 * s, -26),
                    (25 * s, -40),
                    (33 * s, -43),
                    (37 * s, -34),
                    (35 * s, -15),
                    (29 * s, -8),
                ],
                "ffeec9",
                dx=-27,
                dy=-43,
                grain=5,
            )
            p.soft(
                [(23 * s, -25), (31 * s, -38), (33 * s, -26), (30 * s, -17)],
                "3b2420",
                dy=30,
            )
        p.soft(
            [
                (-35, 3),
                (-32, -16),
                (-21, -29),
                (0, -35),
                (23, -29),
                (34, -12),
                (36, 9),
                (28, 22),
                (13, 29),
                (0, 31),
                (-19, 28),
                (-33, 18),
            ],
            "c15121",
            rounding=(-158, -87, -28),
            dy=-76,
            dx=-30,
            grain=[6, 0.4, 78, 2.4],
            light=[(0, -22, 18, 9, [36, 24, 8])],
        )
        for j in range(27):
            u = r.uniform(-25, 25)
            y0 = r.uniform(-27, -14) + abs(u) * 0.23
            p.line(
                [(u, y0), (u * 0.88, y0 + 4), (u * 0.87, y0 + 8)],
                r.uniform(0.36, 1.27),
                r.choice(["943418", "e77935", "e69240"]),
                taper=0.94,
                grain=0,
            )
        for s in [-1, 1]:

            def q(pts, s=s):
                return [(s * u, v) for u, v in pts]

            p.soft(
                q(
                    [
                        (21, -19),
                        (27, -13),
                        (31, -4),
                        (38, 6),
                        (35, 7),
                        (39, 12),
                        (34, 12),
                        (35, 18),
                        (23, 23),
                        (15, 24),
                        (17, 10),
                        (23, -2),
                    ]
                ),
                "ffeac7",
                dy=-51,
                dx=-28 * s,
                grain=4,
            )
            p.soft(
                q([(8, 3), (16, -3), (20, 1), (19, 13), (22, 22), (16, 20), (10, 12)]),
                "5e251e",
                dy=41,
                grain=3,
            )
            p.soft(
                q([(6, -9), (12, -14), (19, -12), (22, -6), (15, -8), (8, -5)]),
                "ffdfad",
                dy=31,
                grain=4,
            )
            if sleep:
                p.line(q([(7, 1), (12, 6), (17, 4), (21, 0)]), 2, "1e1517", taper=0.53)
            else:
                p.oval(14 * s, 2, 5.2, 5.6, "351617")
                p.oval(14 * s, 2, 4.25, 4.55, "1a1014", dy=19)
                p.oval(14 * s - 1.1, 0.25, 1.5, 1.22, "fff6d6", grain=0)
            for i in range(6):
                p.line(
                    q([(30, 1 + 2 * i), (36, 6 + 2 * i), (39, 7 + 2 * i)]),
                    (0.95, 0.1),
                    "efd6ad",
                    grain=0,
                )
        p.soft(
            [
                (-16, 16),
                (-11, 9),
                (-5, 3),
                (0, 1),
                (6, 4),
                (13, 11),
                (16, 18),
                (10, 26),
                (0, 29),
                (-11, 25),
            ],
            "fff1d7",
            dy=-46,
            dx=-19,
            grain=3,
        )
        p.soft([(-7, 12), (-5, 10), (5, 10), (7, 12), (0, 18)], "22171b", dy=-31)
        p.oval(-1, 11, 3, 0.86, "817370")
        for s in [-1, 1]:
            p.line([(0, 17), (s * 2, 23), (s * 8, 20)], 0.92, "4d3028", taper=0.45)
            for i in range(3):
                p.line(
                    [(s * 11, 17 + i * 2), (s * 24, 13 + i * 4), (s * 36, 17 + i * 5)],
                    (0.52, 0.12),
                    "ffebce",
                    grain=0,
                )
    p.group("fronds")
    for x, y, s in [(9, 239, 1), (246, 239, -1), (243, 26, -1)]:
        p.line([(x, y + 24), (x + s * 12, y - 5), (x + s * 45, y - 12)], 1.6, "91a446")
        for j in range(5):
            x0 = x + s * 9 * j
            y0 = y + 11 - j * 6
            p.oval(x0, y0, 13, 5, "648430", s * 48, dy=-50)
            p.oval(x0 + 10 * s, y0 + 10, 14, 5, "a1ae50", s * 22, dx=-61)
    return p.data(), {"groups/right_head/turn_deg": 12}
