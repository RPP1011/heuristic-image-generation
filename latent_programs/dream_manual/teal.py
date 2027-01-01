"""04 • A centered portrait with a plain ground and an open silk collar."""

from dream_sample.paint import Paint

from .faces import OLIVE, face, frame, strand, swept


def make():
    p = Paint()
    p.group("backdrop")
    p.box(-4, -4, 260, 260, "55a7a7", dx=-12, dy=4, grain=1.4)
    frame(p, "woman", "world", 128, 114, 1.13, 0)
    p.group("waves", 0, -27, "woman")
    p.soft(
        [
            (-46, -5),
            (-42, -38),
            (-23, -57),
            (2, -61),
            (32, -51),
            (45, -27),
            (46, 15),
            (51, 44),
            (44, 57),
            (38, 66),
            (-40, 67),
            (-50, 49),
            (-44, 15),
        ],
        "34212a",
        dy=-23,
        dx=-19,
    )
    for s in [-1, 1]:
        for i in range(9):
            strand(
                p,
                [
                    (s * (30 + i), -39),
                    (s * (55 + i), -14),
                    (s * (32 + i), 38),
                    (s * (44 + i * 1.6), 51),
                    (s * (28 + i), 64),
                ],
                7,
                "261d29",
                3,
            )
    p.group("neck", 0, 52, "woman")
    p.soft(
        [(-20, 29), (20, 26), (23, 56), (43, 70), (2, 105), (-42, 70), (-23, 55)],
        "b46952",
        dx=-36,
        dy=51,
        light=[(0, 41, 25, 14, -64)],
    )
    p.group("blouse", 0, 73, "woman")
    p.soft(
        [
            (-129, 154),
            (-115, 96),
            (-82, 75),
            (-37, 60),
            (-20, 56),
            (-10, 74),
            (0, 88),
            (12, 75),
            (21, 56),
            (40, 60),
            (80, 74),
            (105, 91),
            (128, 156),
        ],
        "086479",
        dx=-39,
        dy=-22,
        grain=[3, 0.49, 15, 2.7],
        light=[
            (-44, 82, 18, 14, [5, 53, 42]),
            (58, 84, 9, 30, -25),
            (-13, 103, 12, 28, -34),
            (0, 108, 5, 25, 27),
        ],
    )
    for s in [-1, 1]:
        p.soft(
            [
                (s * 19, 50),
                (s * 37, 59),
                (s * 40, 88),
                (s * 23, 78),
                (s * 3, 91),
                (s * 11, 76),
            ],
            "00404c",
            dy=38,
        )
        p.shape(
            [
                (s * 19, 50),
                (s * 37, 57),
                (s * 39, 84),
                (s * 24, 75),
                (s * 2, 90),
                (s * 13, 70),
            ],
            "0e8190",
            dx=-s * 58,
            dy=5,
        )
        p.line([(s * 38, 83), (s * 24, 75)], 0.68, "4ba8a7", grain=1)
        for j in range(4):
            xx = s * (44 + 6 * j)
            p.line(
                [(xx, 66 + j * 1.7), (xx - s * 7, 85), (xx + s * 13, 122)],
                (1 + j, 0.5),
                "025564",
                taper=0.98,
            )
    p.line([(0, 88), (1, 113), (1, 135)], 1.2, "023f51")
    for y in [98, 114]:
        p.oval(2.5, y, 2.3, 2.3, "063a47")
        p.oval(2, y - 0.55, 2, 2, "dfcaa0", dy=-86)
    frame(p, "head", "woman", 0, 0, 1, 1)
    face(p, "head", OLIVE, "251622", "694525", 0.94, 1.01, 51)
    swept(p, "head", "271c25", -7, 14)
    for s in [-1, 1]:
        p.group("pearl_" + str(s), 40 * s, 18, "head")
        p.oval(40 * s, 18, 2.7, 3, "8c623b")
        p.oval(40 * s, 17.5, 2.4, 2.6, "fff1d4", dy=-60)
    return p.data(), {"groups/head/turn_deg": -8}
