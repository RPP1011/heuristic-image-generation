"""05 • Three faces tilting into the lens at a café table."""

from dream_sample.paint import Paint

from .faces import OLIVE, ROSE, UMBER, face, frame, strand, swept


def make():
    p = Paint()
    p.group("coffee_bar")
    p.box(
        -4,
        -4,
        260,
        260,
        "482b27",
        dy=-52,
        grain=[4, 0.65, 86, 3],
        light=[(102, 0, 60, 40, [134, 89, 48]), (52, 64, 40, 40, 56)],
    )
    for x in [0, 181, 234]:
        p.box(x, -5, x + 34, 134, "ffe4b6", to="6d9389", dx=-16)
        for i in range(20):
            p.oval(
                x + p.r.random() * 32,
                p.r.randint(1, 88),
                p.r.randint(2, 6),
                p.r.randint(3, 7),
                p.r.choice(["c68d49", "bdbd73", "e8c47e", "fff7c9", "849660"]),
                grain=1,
            )
        p.box(x, 36, x + 34, 40, "563329")
    for y in (21, 47):
        for j in range(11):
            x = 41 + j * 12.5
            p.box(
                x,
                y - p.r.randint(8, 16),
                x + 10,
                y,
                p.r.choice(["4b2a23", "cf763d", "37605c", "2d3635", "e4b778"]),
                dx=-33,
            )
            p.box(x + 1, y - 8, x + 9, y - 3, "f3d4a1")
        p.box(34, y, 181, y + 5, "653425", dy=-51)
    for x, y in [(69, 31), (148, 22), (202, 42)]:
        p.group("pendant_" + str(x), x, y)
        p.box(x - 0.6, -3, x + 0.6, y, "22171b")
        p.oval(x, y + 5, 6, 9, "ffea9f", light=[(x, y + 7, 3, 4, 65)])
        p.soft(
            [
                (x - 17, y + 6),
                (x - 11, y - 3),
                (x, y - 8),
                (x + 11, y - 3),
                (x + 17, y + 6),
            ],
            "25504c",
            dy=-42,
            light=[(x - 8, y - 1, 3, 6, 61)],
        )
        p.oval(x, y + 6, 16.6, 1.9, "ffdb7e", dx=41)
    frame(p, "center", "world", 128, 113, 0.88, 0)
    p.soft(
        [
            (-53, 4),
            (-43, -45),
            (-7, -64),
            (29, -58),
            (53, -29),
            (63, 73),
            (66, 109),
            (-61, 107),
        ],
        "3d1f22",
        dy=-18,
    )
    p.soft(
        [(-22, 26), (22, 27), (24, 56), (56, 72), (-2, 108), (-53, 74), (-24, 55)],
        "b2694d",
        dy=22,
        light=[(0, 34, 15, 24, -46)],
    )
    p.group("center_knit", 0, 80, "center")
    p.soft(
        [
            (-84, 158),
            (-73, 79),
            (-37, 61),
            (-16, 77),
            (14, 78),
            (34, 61),
            (72, 82),
            (87, 164),
        ],
        "ac4829",
        dx=-36,
        dy=-18,
    )
    p.line([(-38, 62), (-14, 93), (19, 90), (35, 62)], 3, "ffc67e")
    p.line([(-34, 72), (-11, 103), (14, 93), (34, 71)], 1.2, "e99154")
    frame(p, "middle_face", "center", 0, 0, 1, 3)
    face(p, "middle_face", OLIVE, "291821", "60412e", 1.75, 0.98, 51)
    swept(p, "middle_face", "30191e", 6, 2)
    for s in (-1, 1):
        for i in range(4):
            strand(
                p,
                [
                    (s * (35 + i), -23),
                    (s * (53 + 3 * i), 19),
                    (s * (20 + i), 63),
                    (s * (49 + i), 106),
                ],
                6.8,
                "352022",
                4,
            )
        p.oval(s * 42, 18, 2.9, 3, "ffc27e", dx=-91)
    # Different head angles, profiles and overlapping silhouettes.
    for side, x, y, a, skin, ink, shirt in [
        ("left", 43, 105, -14, UMBER, "1f181f", "224842"),
        ("right", 215, 99, 14, ROSE, "513024", "30416a"),
    ]:
        frame(p, side, "world", x, y, 0.96, a)
        p.group(side + "_shoulders", 0, 62, side)
        p.soft(
            [
                (-26, 21),
                (23, 19),
                (29, 51),
                (63, 66),
                (96, 197),
                (-94, 201),
                (-69, 72),
                (-29, 53),
            ],
            skin[1],
            dy=41,
            light=[(2, 43, 32, 18, -40)],
        )
        p.soft(
            [
                (-97, 213),
                (-72, 72),
                (-32, 51),
                (-16, 66),
                (9, 71),
                (35, 49),
                (71, 70),
                (96, 211),
            ],
            shirt,
            dy=-25,
            rounding=(-94, -20, -42),
            light=[(-38, 77, 16, 30, 30)],
        )
        p.line([(-34, 53), (-8, 87), (27, 71), (34, 50)], 4, "181c2b")
        p.line([(-35, 55), (-5, 94), (29, 74), (36, 53)], 1, "8d9a9c")
        for v in [-1, 1]:
            p.line(
                [(52 * v, 61), (40 * v, 100), (37 * v, 138)], 4, "19292d", taper=0.94
            )
        nm = side + "_face"
        frame(p, nm, side, 0, 0, 1, 0)
        face(
            p,
            nm,
            skin,
            ink,
            "3e5c4a" if side == "right" else "4d3025",
            1.6 if side == "left" else 0.87,
            1.13,
            54,
            beard=side == "left",
        )
        p.active = nm
        if side == "left":
            p.oval(0, -36, 44, 21, ink)
            for j in range(38):
                h = p.r.randint(-53, -31)
                u = p.r.uniform(-41, 41)
                p.oval(
                    u,
                    h + abs(u) * 0.24,
                    p.r.randint(6, 11),
                    p.r.randint(6, 12),
                    "291a1e",
                    light=[(u - 3, h + abs(u) * 0.24 - 6, 5, 4, 20)],
                )
            for s in [-1, 1]:
                # Rings are outlined paths. The middle stays open to the eyes.
                for dy in [-1, 1]:
                    p.line(
                        [
                            (17 * s - 16, 0),
                            (17 * s - 16, 18 * dy),
                            (17 * s + 16, 18 * dy),
                            (17 * s + 16, 0),
                        ],
                        2.1,
                        "21151a",
                        grain=1,
                    )
                    p.line(
                        [
                            (17 * s - 15, 0),
                            (17 * s - 15, 17 * dy),
                            (17 * s + 15, 17 * dy),
                            (17 * s + 15, 0),
                        ],
                        0.5,
                        "c38759",
                        grain=0,
                    )
            p.line([(-2, 0), (0, -3), (2, 0)], 1.8, "25171e")
        else:
            p.soft(
                [
                    (-37, 0),
                    (-39, -31),
                    (-32, -53),
                    (-1, -63),
                    (28, -56),
                    (41, -30),
                    (37, 2),
                    (32, -21),
                    (18, -29),
                    (3, -30),
                    (-27, -22),
                ],
                ink,
                dx=-43,
                dy=22,
            )
            for j in range(11):
                strand(
                    p,
                    [
                        (29, -25 - j),
                        (15, -33 - j * 3),
                        (-24, -25 - j * 4),
                        (-37, -18 - j * 2),
                    ],
                    5,
                    ink,
                    3,
                )
            for j in range(68):
                u = p.r.uniform(-24, 24)
                h = p.r.uniform(9, 16)
                if abs(u) > 8:
                    p.oval(u, h, 0.49, 0.44, "b06c4c", grain=0)
    p.group("table")
    p.shape(
        [(-4, 220), (135, 214), (260, 220), (260, 260), (-4, 260)],
        "b66636",
        to="653326",
        grain=[5, 0.56, 0, 14],
    )
    for i, (x, y, r) in enumerate([(56, 204, 26), (201, 197, 25), (130, 200, 21)]):
        p.group("latte_" + str(i), x, y + 26)
        p.oval(x, y + 31, r * 1.5, 8, "663123")
        p.oval(x, y + 30, r * 1.53, 7, "eec49c", dy=-78)
        p.line(
            [
                (x + r * 0.94, y + 4),
                (x + r * 1.8, y - 7),
                (x + r * 1.6, y + 23),
                (x + r * 0.72, y + 23),
            ],
            4.8,
            "deb699",
        )
        p.soft(
            [
                (x - r, y),
                (x + r, y),
                (x + r * 0.88, y + 17),
                (x + r * 0.5, y + 30),
                (x - r * 0.46, y + 30),
                (x - r * 0.88, y + 16),
            ],
            "edd4ae",
            dx=-54,
            dy=-26,
            rounding=(-149, -12, 0),
        )
        p.oval(x, y, r, 8, "fff9e1")
        p.oval(x, y, r - 2, 6.7, "ac552b", dy=46, rounding=(-78, -83, 0))
        p.soft(
            [
                (x, y + 4),
                (x - 12, y - 1),
                (x - 6, y - 4),
                (x, y - 2),
                (x + 7, y - 4),
                (x + 12, y - 1),
            ],
            "ffe4b7",
        )
    return p.data(), {"groups/left/turn_deg": -3}
