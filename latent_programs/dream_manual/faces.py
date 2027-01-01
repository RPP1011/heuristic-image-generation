"""Local portrait studies. The pivot between the eyes carries the facial parts."""

from dream_sample.paint import blend

PEACH = ("ecac83", "a75445", "6c3530", "ffdaa0")
OLIVE = ("ce886b", "854137", "4c2930", "ffd29a")
UMBER = ("985239", "612d30", "371d22", "f3ad79")
ROSE = ("efba98", "ba6957", "773d3e", "ffddae")


def frame(p, name, parent, x, y, scale=1, angle=0):
    p.group(name, 0, 0, parent, angle)
    p.groups[name].update(shift=[x, y], scale=scale)


def strand(p, path, w, c, n=6):
    p.line(path, w, c, taper=0.8, grain=[3, 0.3, 72, 3])
    for _ in range(n):
        t = p.r.uniform(-w * 0.43, w * 0.43)
        ends = [(x + t, y + t * 0.27) for x, y in path]
        p.line(
            ends,
            p.r.uniform(0.14, 0.68),
            blend(c, "ffb06d", p.r.uniform(0.05, 0.36)),
            taper=0.91,
            grain=0,
        )


def face(
    p, name, skin, ink, iris, smile=0, width=1, chin=52, closed=False, beard=False
):
    b, d, k, l = skin
    p.active = name
    for s in (-1, 1):
        p.oval(39 * s, 8, 6.2, 12, d, -s * 12, light=[(41 * s, 6, 3, 8, 26)])
        p.oval(40 * s, 9, 2.2, 6.5, k, s * 9)
    p.soft(
        [
            (-38, -6),
            (-36, -28),
            (-25, -45),
            (0, -51),
            (27, -43),
            (37, -28),
            (38, 2),
            (35, 19),
            (27 * width, chin - 16),
            (11, chin - 3),
            (0, chin),
            (-11, chin - 3),
            (-27 * width, chin - 16),
            (-35, 18),
        ],
        b,
        dx=-48,
        dy=-19,
        rounding=(-173, -105, -32),
        light=[
            (-13, -22, 17, 17, [28, 24, 19]),
            (0, 11, 4, 16, [24, 24, 17]),
            (-21, 12, 10, 8, [30, 6, 5]),
            (23, 13, 11, 7, [17, -9, -6]),
            (0, 39, 9, 3, -38),
            (-2, 44, 8, 5, 16),
            (-15, -3, 12, 6, [-38, -48, -41]),
            (17, -3, 13, 7, [-48, -53, -40]),
            (30, 19, 6, 15, -20),
        ],
        grain=[3.7, 0.34, 8, 1.1],
        name="skin",
    )
    if beard:
        p.soft(
            [
                (-37, 0),
                (-31, 18),
                (-17, 27),
                (0, 24),
                (18, 27),
                (31, 17),
                (37, 0),
                (33, 25),
                (23, 43),
                (0, chin + 3),
                (-23, 43),
                (-34, 24),
            ],
            ink,
            dx=-30,
            to=blend(ink, "130f17", 0.62),
            grain=[9, 0.5, 80, 2.2],
        )
    for s in [-1, 1]:
        x = 16 * s
        p.group(name + ("_left_eye" if s < 0 else "_right_eye"), x, 0, name)

        def q(pts, s=s, x=x):
            return [(x + s * u, v) for u, v in pts]

        p.soft(
            q(
                [
                    (-10, -10),
                    (-9, -13),
                    (1, -16),
                    (7, -16),
                    (14, -12),
                    (6, -13),
                    (1, -13),
                ]
            ),
            ink,
            dy=-32,
            grain=[3, 0.3, 32, 2],
        )
        if closed:
            p.line(q([(-8, 1), (-1, 5), (6, 3), (13, -2)]), 1.7, ink, taper=0.8)
            p.line(q([(-8, -1), (0, 2), (8, 0)]), 1.2, l, taper=0.9)
            for u in [4, 6, 8, 10]:
                p.line(
                    q([(u, 2.8 - u * 0.21), (u + 2, 3), (u + 4, 2)]), (0.65, 0.1), ink
                )
            continue
        p.soft(
            q(
                [
                    (-9, 1),
                    (-4, -2.6),
                    (1, -3.7),
                    (7, -2.6),
                    (9, -0.2),
                    (4, 2.7),
                    (-1, 3.4),
                ]
            ),
            "f4e4d0",
            dy=36,
            rounding=(-80, -30, 0),
        )
        p.oval(x - 0.4 * s, 0, 3.97, 3.8, "291923")
        p.oval(x - 0.4 * s, 0, 3.33, 3.31, iris, dy=58)
        p.oval(x - 0.4 * s, -0.1, 2.1, 2.7, "150f18")
        p.oval(x - 1.63, -1.2, 1, 0.8, "fffbee", grain=0)
        p.oval(x + 1.28, 1.27, 0.38, 0.38, "fffdee", grain=0)
        p.soft(
            q(
                [
                    (-9, 1),
                    (-3, -4),
                    (3, -4.6),
                    (9, -2.4),
                    (13, -3.5),
                    (10, -1),
                    (7, -0.5),
                    (3, -2.6),
                    (-2, -2.9),
                    (-5, -1.9),
                ]
            ),
            ink,
            grain=1,
        )
        p.line(q([(-7, -3), (0, -9), (7, -7), (10, -4)]), 0.68, d, taper=0.75)
        p.line(q([(-6, 3), (0.5, 6), (7, 3), (9, 0)]), 0.86, k, taper=0.9)
        p.line(q([(-5, 5), (2, 7), (6, 4)]), 1, l, taper=0.92)
        for j in range(4):
            p.line(
                q(
                    [
                        (5 + j * 1.35, -2),
                        (8 + j * 1.23, -4),
                        (9 + j * 1.24, -6 + j * 0.14),
                    ]
                ),
                (0.5, 0.08),
                ink,
                grain=0,
            )
    p.active = name
    p.soft(
        [
            (1, -4),
            (4, 6),
            (6, 13),
            (8, 16),
            (5, 18),
            (0, 19),
            (-6, 17),
            (-7, 15),
            (-1, 16),
            (2, 13),
        ],
        d,
        dx=-52,
        dy=-24,
    )
    p.oval(-1.6, 13.6, 3.3, 1.65, l, -12, dy=-41)
    for s in [-1, 1]:
        p.oval(s * 4.9, 16.65, 1.7, 0.68, k, -s * 15)
        p.line([(s * 7, 12), (s * 10, 16), (s * 7, 18)], 0.65, d, taper=0.94)
    p.group(name + "_mouth", 0, 30, name)
    t = 11 + smile * 2
    a = 30 - 3.8 * smile if smile <= 1 else 30 - 2 * smile
    p.soft(
        [
            (-t, a),
            (-4, 26.5),
            (0, 27.5),
            (4, 26.5),
            (t, a),
            (8, 33 + smile),
            (0, 35 + smile),
            (-7, 33 + smile),
        ],
        "a13a3f",
        to="e67f6c",
    )
    p.line([(-t, a), (0, 32.5 + smile), (t, a)], 1.6, "61202a", taper=0.78)
    if smile > 1:
        p.soft(
            [
                (-t + 1, a + 0.3),
                (-4, 29),
                (4, 29),
                (t - 1, a + 0.3),
                (7, 33),
                (0, 34),
                (-8, 32),
            ],
            "57252a",
        )
        p.soft(
            [(-t + 2, a + 0.7), (-5, 29), (5, 29), (t - 2, a + 0.7), (6, 32), (-5, 32)],
            "fff5db",
            dy=27,
        )
    p.line(
        [(-6, 32 + smile), (0, 35 + smile), (4, 33 + smile)], 1, "ffaf88", taper=0.95
    )


def swept(p, name, ink, part, drop=9):
    """Swept hairline with a side part and long temple locks."""
    p.group(name + "_part", part, -45, name)
    for s in [-1, 1]:
        p.soft(
            [
                (part, -43),
                (part + s * 8, -53),
                (s * 30, -46),
                (s * 43, -29),
                (s * 43, -3),
                (s * 36, drop),
                (s * 34, -14),
                (s * 20, -27),
                (part, -39),
            ],
            ink,
            dx=s * 22,
            dy=-12,
            grain=4,
        )
        for j in range(11):
            v = j / 10
            strand(
                p,
                [
                    (part, -41 - v * 10),
                    (s * (18 + v * 7), -24 - v * 42),
                    (s * (35 + v * 18), -34 + v * 4),
                    (s * (34 + v * 8), drop - v * 15),
                ],
                2.7,
                blend(ink, "a17350", p.r.uniform(0, 0.18)),
                2,
            )
