"""Shared glazed-ceramic, lettering, drink and support geometry."""

import math

import numpy as np

from .paint import Paint, blend


def cup(plan, seed):
    p = Paint(seed)
    r = p.r
    tea = plan["drink"] == "tea"
    cx = 124 if tea else 111
    top = 107 if tea else 96
    lip = 56 if tea else 58
    foot = 186 if tea else 202
    p.group("interior")
    p.box(
        -2,
        -2,
        258,
        258,
        "193335" if tea else "4d2e28",
        dx=[-44, -30, -24],
        dy=[-22, -6, 4],
        light=[
            (16, 75, 35, 90, [92, 64, 31]),
            (103, 43, 67, 41, [24, 20, 8]),
            (213, 110, 39, 38, [-28, -17, -8]),
        ],
        grain=5,
    )
    if tea:
        p.box(-2, -2, 22, 145, "bec5a3", to="5e796b", grain=7)
        p.box(22, -2, 29, 140, "533b2b", dx=-42)
        p.box(31, -2, 34, 140, "926847", dx=-38)
        for j in range(21):
            x = r.uniform(0, 19)
            y = r.uniform(1, 113)
            p.oval(
                x,
                y,
                r.uniform(0.6, 3.1),
                r.uniform(1, 5),
                blend("fff2ce", "93a081", y / 123),
            )
    else:
        for i in range(5):
            x = 16 + i * 57
            p.box(x, -1, x + 2, 142, "261c1b", dx=16, grain=4)
            p.box(x + 2, -1, x + 4, 142, "634333", dx=-17)
        p.shape(
            [(-1, 58), (105, -1), (148, -1), (-1, 105)], "a0683a", to="60432e", grain=9
        )
    p.group("counter", cx, foot)
    p.box(
        -1,
        131,
        257,
        258,
        "ad6741" if tea else "a16643",
        dx=[-63, -58, -44],
        dy=[-35, -38, -33],
        light=[
            (39, 160, 60, 43, [95, 90, 64]),
            (151, foot + 5, 66, 18, [-74, -60, -42]),
            (110, foot, 53, 9, [-80, -53, -34]),
            (216, 222, 70, 24, [51, 25, 3]),
        ],
        grain=[12, 0.67, 177, 19],
    )
    for i, y in enumerate([134, 147, 169, 202, 245]):
        p.line([(-4, y + 3), (259, y - 6)], 0.65, "533322", dx=-37)
        p.line([(-4, y + 4), (259, y - 5)], 0.42, "edb56f", dx=-58)
    for i in range(78):
        x = r.uniform(-40, 247)
        y = r.uniform(134, 257)
        if abs(x - cx) < 53 and y < foot + 15:
            continue
        p.line(
            [(x, y), (x + 35, y - 1), (x + r.uniform(44, 107), y - 2.8)],
            r.uniform(0.1, 0.65),
            r.choice(["804428", "a56234", "c9874b", "d89b55"]),
            taper=0.98,
        )
    p.group("vessel", cx, foot)
    if tea:
        p.group("saucer", cx, 189)
        p.oval(
            cx,
            189,
            77,
            18,
            "132528",
            to="112226",
            light=[(65, 184, 31, 13, [32, 55, 44])],
        )
        p.oval(
            cx,
            185,
            79,
            17,
            "447b72",
            dx=-49,
            dy=-21,
            light=[(68, 191, 21, 3, [93, 93, 68])],
            grain=9,
        )
        p.oval(cx, 184, 76, 15, "204b48", dy=-22, rounding=(55, 102, 0), grain=7)
        p.oval(cx, 189, 43, 7, "0b2325", grain=6)
    p.group("handle", cx + lip - 2, top + 39, "vessel")
    handle = "376862" if tea else "bea180"
    p.soft(
        [
            (cx + lip - 3, top + 9),
            (cx + lip + 19, top + 3),
            (cx + lip + 32, top + 10),
            (cx + lip + 33, top + 26),
            (cx + lip + 24, top + 42),
            (cx + lip + 1, top + 57),
            (cx + lip - 10, top + 64),
            (cx + lip - 16, top + 54),
            (cx + lip + 9, top + 40),
            (cx + lip + 21, top + 26),
            (cx + lip + 21, top + 15),
            (cx + lip + 13, top + 12),
            (cx + lip - 6, top + 20),
        ],
        handle,
        dy=-58,
        dx=25,
        grain=7,
        light=[
            (cx + lip + 24, top + 7, 11, 3, 64),
            (cx + lip + 13, top + 41, 12, 3, -32, -58),
        ],
    )
    p.line(
        [
            (cx + lip + 1, top + 10),
            (cx + lip + 19, top - 3),
            (cx + lip + 32, top + 8),
            (cx + lip + 31, top + 18),
        ],
        1.5,
        "e8e3bf",
        taper=0.94,
    )
    p.group("ceramic", cx, top, "vessel")
    if tea:
        palette = "478d86"
        base = 32
    else:
        palette = "fff1d7"
        base = 45
    if not tea:
        p.oval(
            cx + 9,
            foot + 3,
            61,
            12,
            "68381f",
            dx=-8,
            dy=21,
            rounding=(56, 65, 0),
            grain=[7, 0.45, 178, 16],
        )
        p.oval(cx, foot + 3, 48, 8, "3d2318", to="562f19", grain=4)
    p.oval(
        cx,
        foot - 4,
        base + 1,
        10,
        "173331" if tea else "80573d",
        dx=-64,
        to="142828" if tea else "78503e",
    )
    p.soft(
        [
            (cx - lip, top),
            (cx - lip + 3, top + (foot - top) * 0.47),
            (cx - base - 7, foot - 14),
            (cx - base - 4, foot - 4),
            (cx - base + 7, foot + 1),
            (cx, foot + 4),
            (cx + base - 7, foot + 1),
            (cx + base + 4, foot - 4),
            (cx + base + 7, foot - 14),
            (cx + lip - 2, top + 40),
            (cx + lip, top),
            (cx, top + 4),
        ],
        palette,
        dx=[-66, -72, -68] if tea else [-84, -97, -113],
        dy=[-36, -43, -51],
        rounding=(-167, -67, -21),
        light=[
            (cx - 32, top + 36, 12, 54, [46, 44, 36]),
            (cx + 52, top + 49, 5, 42, [29, 22, 26]),
            (cx, foot + 4, 35, 6, [-42, -48, -49]),
            (cx - 48, top + 20, 2.6, 34, -7, [53, 56, 45]),
        ],
        grain=9 if tea else 3,
        name="glaze",
    )
    if tea:
        for j in range(102):
            y = r.uniform(18, 70)
            x = r.uniform(-52 + y * 0.24, 52 - y * 0.24)
            a = r.uniform(0.14, 0.68)
            p.oval(
                cx + x,
                top + y,
                a,
                a * 0.7,
                blend("183839", "79946b", r.random()),
                grain=0,
            )
        for y in [22, 26, 59]:
            w = 50 - y * 0.2
            p.line(
                [(cx - w, top + y - 4), (cx, top + y + 16), (cx + w, top + y - 4)],
                0.88,
                "244d45",
                taper=0.62,
            )
        for x in [-27, -13, 0, 13, 27]:
            y = top + 43 - x * x * 0.004
            p.line(
                [(cx + x, y + 7), (cx + x - 1, y), (cx + x + 4, y - 9)], 0.65, "e0c790"
            )
            p.soft(
                [
                    (cx + x, y + 2),
                    (cx + x - 4, y),
                    (cx + x - 5, y - 5),
                    (cx + x - 1, y - 3),
                ],
                "eddaaa",
            )
            p.soft(
                [
                    (cx + x + 1, y - 3),
                    (cx + x + 4, y - 6),
                    (cx + x + 7, y - 6),
                    (cx + x + 4, y - 2),
                ],
                "f1d59a",
            )
    if plan.get("inscription"):
        p.group("inscription", cx, top + 53, "ceramic")
        p.shape(
            [
                (cx - 45, top + 33),
                (cx + 44, top + 33),
                (cx + 43, top + 64),
                (cx - 44, top + 64),
            ],
            "312522",
            text=plan["inscription"],
            grain=1,
            name="print",
        )
    p.group("rim", cx, top, "vessel")
    p.oval(cx, top, lip + 1, 15, "e9debc" if tea else "fff9ea", dx=-43, grain=3)
    p.oval(cx, top, lip - 2, 13, "355046" if tea else "835332", dx=79, dy=-45, grain=6)
    p.group("drink", cx, top, "vessel")
    p.oval(
        cx,
        top + 2.3,
        lip - 4,
        10.15,
        "90420d" if tea else "d98f47",
        dx=-52,
        dy=31,
        grain=10,
    )
    p.oval(
        cx,
        top + 2.6,
        lip - 6,
        9.1,
        "562208" if tea else "b66827",
        dx=-56,
        dy=48,
        light=[(cx - 28, top - 1, 11, 4, [78, 58, 37])],
        grain=4,
    )
    if tea:
        p.line(
            [(cx - 44, top + 2), (cx - 29, top - 6), (cx - 1, top - 4)],
            1.4,
            "fec067",
            taper=0.95,
        )
        p.line(
            [(cx - 38, top + 4), (cx - 28, top + 1), (cx - 29, top + 8)],
            1.1,
            "ffdd92",
            taper=0.98,
        )
    else:
        for i in range(6):
            w = 34 - i * 4.4
            y = top + 6 - i * 1.8
            p.soft(
                [
                    (cx, y + 3),
                    (cx - w * 0.8, y),
                    (cx - w, y - 2.1),
                    (cx - w * 0.53, y - 1.2),
                    (cx, y + 1),
                    (cx + w * 0.6, y - 1.7),
                    (cx + w, y - 2),
                    (cx + w * 0.8, y),
                ],
                "fff1c8",
                grain=5,
            )
        p.line(
            [(cx - 8, top - 6), (cx + 4, top + 2), (cx + 7, top + 11)],
            (3, 0.2),
            "fbebbc",
        )
    for j in range(66):
        a = r.uniform(0, math.tau)
        t = r.uniform(0.88, 1)
        sz = r.uniform(0.17, 0.84)
        p.oval(
            cx + t * math.cos(a) * (lip - 5),
            top + 2.5 + 9 * t * math.sin(a),
            sz,
            sz * 0.52,
            "fac271" if tea else "ffe5a6",
            grain=0,
        )
    if plan["steam"]:
        p.group("steam", cx, top, "vessel")
        for j, (x, y, h) in enumerate([(-18, 76, 58), (1, 62, 80), (15, 78, 50)]):
            path = [
                (cx + x + 9 * math.sin(t * 7 + 0.35 * j) + t * 10, top - 4 - h * t)
                for t in np.linspace(0, 1, 26)
            ]
            p.shape(
                path
                + [
                    (u + (0.35 + 2.1 * math.sin(math.pi * i / 25)), v)
                    for i, (u, v) in reversed(list(enumerate(path)))
                ],
                "5d7472",
                to="c6cabc",
                grain=9,
            )
    if plan["leaves"]:
        p.group("tea_leaves", 67, 221)
        for j in range(35):
            x, y = r.gauss(66, 17), r.gauss(221, 6)
            w = r.uniform(4, 12)
            a = r.uniform(-1.1, 1.1)
            p.line(
                [(x, y + 1), (x + w * 0.5, y + 2 + a), (x + w, y - 2 * a)],
                2.3,
                "633c24",
                taper=0.78,
            )
            p.line(
                [
                    (x, y),
                    (x + w * 0.35, y - 2 * a),
                    (x + w * 0.64, y + 2),
                    (x + w, y - 2 * a),
                ],
                r.uniform(1.2, 3.8),
                r.choice(["253124", "4e4e1f", "31331b", "1b281c"]),
                to="151b15",
                taper=0.9,
            )
    return p.data()
