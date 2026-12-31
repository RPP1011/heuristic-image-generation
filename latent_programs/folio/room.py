"""A sunlit room with a wall gallery, a table and four chairs."""

from .layout import Layout, box, oval


def layout():
    p = Layout()
    s = p.surface
    g = p.group
    g("gallery", 129, 78)
    g("clock", 104, 28, "gallery")
    g("table", 102, 171)
    g("apple", 108, 159, "table")
    g("chair", 77, 202)
    s(
        "back",
        "world",
        box(-2, -2, 259, 259),
        2,
        lights={
            "light": [106, 90, 36, 92],
            "left": [53, 96, 12, 85],
            "dim": [211, 107, 19, 129],
            "sun": [76, 36, 26, 77],
        },
        marks={
            "baseboard": [2, 50, 192, 129, 194, 224, 199],
            "corner": [1, 223, 0, 221, 98, 216, 205],
        },
    )
    s(
        "floor",
        "world",
        [0, 189, 219, 204, 259, 193, 259, 260, -2, 260],
        4,
        lights={"dark": [108, 251, 74, 24]},
    )
    s("alcove", "world", [232, 0, 257, -3, 258, 254, 226, 226, 218, 201], details=8)
    s(
        "door",
        "world",
        [240, 19, 256, 5, 257, 258, 225, 258, 232, 173],
        lights={"shade": [229, 182, 13, 62]},
        details=7,
    )
    s(
        "screen",
        "world",
        [235, 24, 256, 0, 257, 92, 235, 84],
        5,
        details=4,
        threshold=19,
    )
    s(
        "extinguisher",
        "world",
        [224, 58, 226, 52, 231, 54, 232, 86, 223, 86],
        marks={"band": [3, 224, 76, 231, 76]},
        details=4,
    )
    s(
        "window",
        "world",
        [-2, -3, 25, -2, 29, 137, 0, 152],
        lights={"light": [14, 82, 21, 90]},
    )
    s("pot", "world", box(11, 121, 24, 134), 5, details=4)
    s(
        "plant",
        "world",
        [
            9,
            125,
            10,
            102,
            18,
            103,
            24,
            100,
            31,
            106,
            29,
            113,
            34,
            123,
            24,
            118,
            22,
            121,
        ],
        [19, 1.2, 52, 1.5],
        smooth=True,
        details=11,
        threshold=19,
    )
    s(
        "curtain",
        "world",
        [-3, -2, 9, -2, 8, 45, 13, 101, 19, 150, 20, 200, 16, 250, 14, 257, -2, 257],
        [8, 2, 77, 1.5],
        marks={"pleat": [1.5, 5, 0, 4, 75, 10, 127, 15, 190, 9, 252]},
        details=13,
        threshold=18,
    )
    # Framed prints use common border geometry with individual interiors.
    for i, (x, y, r, b) in enumerate(
        [
            (128, 13, 159, 37),
            (176, 25, 191, 39),
            (96, 50, 114, 104),
            (161, 45, 201, 78),
            (66, 76, 86, 101),
            (126, 90, 157, 114),
            (174, 85, 194, 106),
            (131, 63, 147, 83),
        ]
    ):
        k = f"print_{i + 1}"
        g(k, (x + r) / 2, (y + b) / 2, "gallery")
        s(
            k + "_frame",
            k,
            box(x - 1, y - 1, r + 2, b + 1),
            3,
            marks={"rim": [0.7, x, b, x, y, r, y], "side": [0.8, r, y, r, b]},
        )
        s(
            k + "_art",
            k,
            box(x + 1.5, y + 1.5, r - 1.5, b - 2),
            [9, 1.5, 30, 1.1],
            details=13,
            threshold=19,
        )
    s(
        "hook",
        "gallery",
        [137, 62, 139, 42, 145, 40, 144, 42, 140, 43, 140, 61, 143, 64, 133, 64],
        details=3,
    )
    s(
        "flower",
        "gallery",
        [66, 56, 75, 42, 84, 56, 75, 66],
        8,
        lights={"bud": [76, 52, 4, 3]},
        details=8,
        threshold=16,
    )
    s(
        "casing",
        "clock",
        oval(104, 28, 12.6, 12.7),
        2,
        marks={"rim": [0.7, 96, 19, 104, 16, 114, 21]},
    )
    s(
        "dial",
        "clock",
        oval(104, 28, 10, 10),
        4,
        marks={"long": [0.5, 104, 28, 111, 27.5], "short": [0.58, 104, 28, 98, 25]},
        details=6,
        threshold=13,
    )
    s(
        "rear_chair",
        "world",
        [106, 128, 144, 129, 142, 183, 107, 184],
        marks={
            f"opening_{i}": [1.4, 111 + i * 5.3, 135, 110 + i * 5.4, 151]
            for i in range(6)
        },
    )
    s(
        "left_chair",
        "world",
        [40, 147, 50, 141, 60, 137, 70, 177, 49, 181],
        marks={
            f"opening_{i}": [0.75, 44 + i * 3.2, 151 - i, 51 + i * 3.2, 170 - i]
            for i in range(5)
        },
    )
    s(
        "right_chair",
        "world",
        [
            172,
            140,
            177,
            142,
            166,
            176,
            165,
            211,
            172,
            258,
            164,
            259,
            158,
            219,
            145,
            220,
            125,
            218,
            127,
            194,
            160,
            195,
            166,
            163,
        ],
        lights={"seat": [150, 207, 7, 7]},
        details=5,
    )
    s(
        "cloth",
        "table",
        [
            32,
            208,
            33,
            185,
            50,
            174,
            158,
            149,
            161,
            166,
            144,
            206,
            146,
            224,
            134,
            207,
            99,
            205,
            58,
            211,
            43,
            200,
        ],
        3,
        marks={"fold": [2, 150, 177, 143, 199, 146, 221]},
        details=10,
    )
    s(
        "tabletop",
        "table",
        [34, 184, 85, 146, 159, 149, 139, 193],
        [8, 1, -12, 1.6],
        lights={
            "fruit_shadow": [115, 166, 10, 2.2],
            "stitching": [145, 179, 3, 20, 19],
        },
        details=19,
        threshold=18,
        shadow="apple",
    )
    s(
        "fruit",
        "apple",
        [98, 158, 102, 153, 109, 152, 115, 152, 119, 158, 116, 165, 110, 167, 101, 165],
        smooth=True,
        lights={"spot": [102, 155, 2, 1.5], "glow": [110, 154, 6, 4]},
        details=6,
        threshold=15,
    )
    s("stem", "apple", [109, 148, 111, 148, 112, 154, 110, 154])
    s(
        "near_seat",
        "chair",
        [50, 203, 126, 216, 123, 257, 47, 258],
        3,
        lights={"edge": [102, 228, 13, 10]},
    )
    s(
        "backrest",
        "chair",
        [46, 167, 107, 171, 107, 183, 48, 180],
        marks={"top": [0.55, 47, 168, 77, 168, 105, 172]},
    )
    for i in range(7):
        x = 48 + i * 9.2
        dx = 10 - i * 1.6
        s(
            "slat_" + str(i + 1),
            "chair",
            [x, 177, x + 4, 177, x + 4 + dx, 260, x + dx, 260],
        )
    return p
