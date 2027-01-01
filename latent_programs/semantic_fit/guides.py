"""Manual structural annotations, in 256-unit full-frame coordinates.

Only the authoring step imports this file. No guide or family dispatch table
is used by prediction. Ellipses, rods and repeated decorations save typing.
"""

import json
from math import cos, hypot, pi, sin
from pathlib import Path

from .sources import CACHE, ROSTER, RUN, load_skill


def ellipse(x, y, w, h, angle=0, n=16):
    a = angle * pi / 180
    p = []
    for i in range(n):
        u, v = w * cos(2 * pi * i / n), h * sin(2 * pi * i / n)
        p.extend([x + u * cos(a) - v * sin(a), y + v * cos(a) + u * sin(a)])
    return p


def rect(x, y, r, b):
    return [x, y, r, y, r, b, x, b]


def bar(x, y, u, v, w):
    q = w * 0.5 / hypot(u - x, v - y)
    a, b = q * (v - y), q * (x - u)
    return [x + a, y + b, u + a, v + b, u - a, v - b, x - a, y - b]


class Canvas:
    def __init__(self, bounds):
        self.groups = {}
        self.surfaces = {}
        self.group("world", None, 128, 128)
        self.group("setting", "world", 128, 128)
        self.put("margin", "world", rect(-1, -1, 257, 257))
        if bounds == [0, 0, 256, 256]:
            self.surfaces.pop("margin")
            bounds = [-1, -1, 257, 257]
        self.put("field", "setting", rect(*bounds), curve=True, grain=2)

    def group(self, key, parent, x, y):
        assert key not in self.groups and (parent is None or parent in self.groups)
        self.groups[key] = {
            "parent": parent,
            "pivot": [x, y],
            "shift": [0, 0],
            "turn_deg": 0,
        }

    def put(
        self,
        key,
        parent,
        points,
        *,
        soft=False,
        curve=False,
        grain=0,
        marks=None,
        light=None,
    ):
        assert key not in self.surfaces and parent in self.groups
        o = {
            "outline": [round(t, 2) for t in points],
            "parent": parent,
            "depth": len(self.surfaces) + 1,
        }
        if soft:
            o["smooth"] = True
        if curve:
            o["rounded"] = True
        if grain:
            o["grain"] = [grain, 0.71, 7, 1.6, 79 + o["depth"]]
        if marks:
            o["marks"] = {k: v[1:] for k, v in marks.items()}
            signs = {k: v[0] for k, v in marks.items() if v[0]}
            if signs:
                o["polarity"] = signs
        if light:
            o["light"] = light
        self.surfaces[key] = o

    def scene(self):
        return {
            "units": "px at 256 square",
            "groups": self.groups,
            "surfaces": self.surfaces,
        }


def bird(c, k):
    # The original shorebird was already authored in the cat workflow.
    if k == 40971:
        old = json.loads(Path("run/inverse_probe/shore/geometry.json").read_text())
        c.groups = old["groups"]
        c.surfaces = old["surfaces"]
        return
    g, p = c.group, c.put
    if k == 29160:
        p(
            "reflection",
            "setting",
            [92, 202, 111, 159, 153, 149, 219, 182, 171, 201, 121, 207],
            curve=True,
            grain=9,
            soft=True,
        )
        p(
            "shadow",
            "setting",
            [125, 126, 157, 111, 186, 109, 255, 116, 174, 123],
            curve=True,
        )
        pivot = (147, 87)
        body = [
            103,
            74,
            115,
            66,
            142,
            61,
            174,
            73,
            210,
            80,
            169,
            99,
            153,
            105,
            131,
            100,
            113,
            88,
        ]
        head = (118, 77, 113, 65, 13, 12)
        eye = (109, 63, 1.6)
        bill = [102, 68, 105, 71, 85, 80]
        wing = [127, 69, 144, 62, 164, 65, 184, 74, 220, 77, 192, 84, 159, 94, 136, 89]
        legs = [[154, 99, 158, 112, 139, 120, 126, 128], [168, 98, 171, 125, 157, 126]]
        detail = [-1, 1, 136, 75, 151, 71, 171, 77, 189, 78]
    elif k == 29853:
        p(
            "sea",
            "setting",
            [0, 65, 256, 58, 256, 221, 0, 221],
            curve=True,
            grain=24,
            light={
                "foam": [174, 144, 69, 19],
                "ripple": [39, 95, 31, 8],
                "wake": [117, 200, 94, 13],
            },
        )
        p(
            "rocks",
            "setting",
            [0, 216, 89, 210, 139, 198, 164, 208, 243, 200, 256, 197, 256, 230, 0, 230],
            grain=26,
        )
        pivot = (143, 163)
        body = [
            143,
            101,
            161,
            100,
            175,
            131,
            180,
            152,
            165,
            177,
            147,
            188,
            114,
            179,
            96,
            164,
            128,
            143,
            143,
            131,
        ]
        head = (154, 112, 154, 95, 15, 15)
        eye = (161, 86, 1.8)
        bill = [166, 88, 179, 92, 182, 98, 167, 95]
        wing = [
            69,
            152,
            111,
            153,
            139,
            128,
            155,
            135,
            166,
            153,
            145,
            168,
            103,
            171,
            110,
            163,
        ]
        legs = [
            [135, 186, 134, 211, 144, 215],
            [149, 186, 158, 194, 168, 195, 174, 202],
        ]
        detail = [1, 2.4, 94, 153, 114, 151, 134, 137, 148, 132]
    else:
        p(
            "water",
            "setting",
            [0, 138, 93, 145, 161, 143, 256, 138, 256, 209, 0, 209],
            grain=7,
            curve=True,
        )
        p("ripple", "setting", ellipse(149, 166, 50, 4), grain=5)
        pivot = (150, 150)
        body = [124, 133, 146, 124, 160, 135, 191, 148, 177, 161, 143, 165, 128, 157]
        head = (139, 133, 136, 119, 11, 12)
        eye = (132, 116, 1.4)
        bill = [128, 113, 128, 120, 118, 117]
        wing = [145, 135, 156, 137, 178, 145, 204, 147, 168, 157, 144, 154]
        legs = []
        detail = [1, 1.2, 151, 139, 161, 144, 174, 148]
    g("bird", "setting", *pivot)
    for i, leg in enumerate(legs):
        key = ("planted_leg", "raised_leg")[i]
        g(key, "bird", *leg[:2])
        for j in range(0, len(leg) - 2, 2):
            p(key + str(j), key, bar(*leg[j : j + 4], 2.4 if j == 0 else 1.5))
    p("body", "bird", body, soft=True, curve=True, grain=4)
    g("wing", "bird", *wing[0:2])
    p("wing", "wing", wing, soft=True, curve=True, grain=9, marks={"quill": detail})
    hx, hy, x, y, a, b = head
    g("head", "bird", hx, hy)
    p(
        "crown",
        "head",
        ellipse(x, y, a, b),
        curve=True,
        grain=3,
        marks={
            "brow": [
                -1,
                0.85,
                eye[0] - 5,
                eye[1] + 1,
                eye[0],
                eye[1],
                eye[0] + 4,
                eye[1],
            ]
        },
    )
    g("bill", "head", *bill[:2])
    p("beak", "bill", bill)
    g("eye", "head", *eye[:2])
    p("iris", "eye", ellipse(*eye, eye[2], n=8))


def airplane(c, k):
    p, g = c.put, c.group
    if k == 12138:
        hull = [
            78,
            117,
            86,
            114,
            108,
            117,
            138,
            123,
            152,
            124,
            166,
            118,
            154,
            129,
            142,
            130,
            117,
            128,
            92,
            124,
            80,
            120,
        ]
        fin = [141, 123, 155, 112, 158, 112, 153, 126]
        wing = [
            104,
            123,
            146,
            104,
            151,
            99,
            148,
            105,
            120,
            129,
            112,
            139,
            108,
            139,
            109,
            129,
        ]
        engine = (112, 127, 7, 3)
    elif k == 17147:
        hull = [
            87,
            133,
            97,
            126,
            129,
            125,
            167,
            126,
            199,
            121,
            198,
            128,
            176,
            136,
            141,
            137,
            100,
            137,
            89,
            136,
        ]
        fin = [180, 126, 196, 114, 206, 114, 198, 127]
        wing = [134, 136, 169, 122, 174, 122, 154, 138, 149, 144, 145, 144]
        engine = (148, 138, 6, 3)
    elif k == 22797:
        p(
            "ground",
            "setting",
            [0, 166, 256, 169, 256, 213, 0, 213],
            grain=7,
            curve=True,
        )
        for i, x in enumerate(range(20, 256, 38)):
            p(f"post{i}", "setting", bar(x, 160, x + 2, 213, 1.6))
        p("wire", "setting", bar(0, 167, 256, 171, 1.1))
        hull = [
            41,
            115,
            51,
            110,
            90,
            111,
            179,
            110,
            201,
            112,
            214,
            119,
            206,
            124,
            176,
            127,
            92,
            129,
            61,
            125,
            45,
            121,
        ]
        fin = [47, 116, 38, 82, 45, 83, 67, 108, 95, 115, 64, 119]
        wing = [111, 127, 85, 102, 90, 103, 100, 111, 143, 123, 139, 128]
        engine = (142, 127, 9, 5)
        p("gear", "setting", bar(126, 128, 125, 135, 3))
    else:
        p("bay", "setting", rect(0, 165, 256, 213.5), grain=4, curve=True)
        p("jetty", "setting", rect(0, 153, 256, 166), grain=4)
        hull = [
            56,
            131,
            69,
            127,
            112,
            132,
            150,
            136,
            189,
            134,
            187,
            139,
            162,
            145,
            106,
            143,
            71,
            137,
        ]
        fin = [166, 136, 190, 113, 195, 113, 186, 137]
        wing = [105, 137, 158, 133, 176, 128, 162, 135, 126, 142, 112, 143]
        engine = (106, 140, 8, 4)
    x, y, w, h = engine
    g("airplane", "setting", x, y)
    if k == 22797:
        c.surfaces["gear"]["parent"] = "airplane"
    g("tail", "airplane", *fin[:2])
    p("fin", "tail", fin, curve=True)
    p(
        "fuselage",
        "airplane",
        hull,
        soft=True,
        curve=True,
        marks={"row": [-1, 0.64, *hull[2:8]]},
    )
    g("wing", "airplane", *wing[:2])
    p("wing", "wing", wing, curve=True)
    g("engine", "wing", x, y)
    p("nacelle", "engine", ellipse(x, y, w, h), curve=True)
    g("cockpit", "airplane", *hull[2:4])
    cx = hull[2] + (5 if k != 22797 else 151)
    p("glass", "cockpit", ellipse(cx, hull[3] + 2.4, 3.4, 1.2))
    if k == 22797:
        c.groups["cockpit"]["pivot"] = [cx, 114]
        p("wheel", "airplane", ellipse(125, 134, 3, 2))
        p("front_wheel", "airplane", ellipse(196, 132, 1.5, 1.5))
    if k == 5991:
        p("wheel", "airplane", ellipse(125, 149, 4, 2))
        p("front_wheel", "airplane", ellipse(68, 143, 1.4, 1.8))


def pizza(c, k):
    g, p = c.group, c.put
    if k == 4260:
        disk = (125, 145, 116, 94, -4)
        # Stop at the lower edge of this photo.
        toppings = [
            (36, 122),
            (68, 90),
            (93, 87),
            (130, 76),
            (182, 86),
            (144, 100),
            (121, 112),
            (78, 139),
            (54, 161),
            (98, 167),
            (129, 191),
            (168, 184),
            (195, 128),
            (194, 154),
            (150, 141),
        ]
        garnish = [
            (69, 104),
            (83, 129),
            (109, 111),
            (126, 76),
            (173, 116),
            (208, 149),
            (130, 141),
            (105, 185),
            (28, 179),
        ]
        p("board", "setting", ellipse(127, 145, 122, 98), curve=True)
    elif k == 15203:
        disk = (126, 135, 84, 84, 0)
        toppings = [
            (82, 106),
            (106, 88),
            (138, 100),
            (177, 112),
            (99, 138),
            (128, 131),
            (153, 149),
            (76, 163),
            (93, 179),
            (147, 184),
            (170, 155),
            (141, 112),
        ]
        garnish = [
            (106, 77),
            (71, 132),
            (103, 169),
            (139, 86),
            (124, 108),
            (191, 117),
            (161, 181),
        ]
        p(
            "tray",
            "setting",
            [28, 37, 256, 65, 256, 224, 9, 224],
            curve=True,
            marks={"rim": [1, 1.4, 30, 45, 129, 56, 249, 69]},
        )
    elif k == 397:
        disk = (130, 132, 133, 75, -11)
        toppings = [
            (26, 132),
            (60, 99),
            (84, 82),
            (110, 105),
            (136, 73),
            (178, 79),
            (200, 102),
            (178, 128),
            (104, 141),
            (69, 167),
            (133, 178),
            (200, 146),
        ]
        garnish = [
            (55, 108),
            (41, 124),
            (114, 78),
            (143, 100),
            (81, 157),
            (134, 150),
            (178, 139),
            (99, 145),
            (196, 91),
            (153, 78),
        ]
        p("platter", "setting", ellipse(133, 139, 140, 81, -11), curve=True)
    else:
        disk = (116, 148, 114, 42, 0)
        toppings = [
            (29, 148),
            (69, 143),
            (95, 152),
            (113, 135),
            (162, 131),
            (185, 143),
            (156, 166),
            (86, 167),
            (41, 157),
        ]
        garnish = [(51, 145), (85, 156), (112, 134), (141, 141), (162, 141), (178, 140)]
        p("table", "setting", [0, 93, 256, 89, 256, 213, 0, 213], curve=True)
        p("board", "setting", ellipse(115, 168, 114, 45), curve=True)
        p(
            "bottle",
            "setting",
            [87, 42.5, 130, 42.5, 130, 106, 119, 109, 91, 107],
            curve=True,
            marks={"label": [0, 6, 91, 73, 125, 72]},
        )
        p(
            "glass",
            "setting",
            [139, 43, 183, 43, 173, 106, 144, 105],
            grain=8,
            curve=True,
        )
    x, y, a, b, angle = disk
    g("pizza", "setting", x, y)
    g("crust", "pizza", x, y)
    p(
        "rim",
        "crust",
        ellipse(*disk, n=32),
        curve=True,
        grain=14,
        light={
            "char": [x - a * 0.8, y + b * 0.4, 11, 7],
            "baked": [x + a * 0.7, y - b * 0.5, 13, 8],
        },
    )
    g("cheese", "pizza", x, y)
    p(
        "filling",
        "cheese",
        ellipse(x, y, 0.91 * a, 0.86 * b, angle, n=28),
        curve=True,
        grain=23,
    )
    for i, (u, v) in enumerate(toppings):
        key = f"slice_{i + 1}"
        g(key, "cheese", u, v)
        p(
            key,
            key,
            ellipse(u, v, 0.15 * a, 0.16 * b, angle + i % 3 * 12, n=10),
            grain=13,
            curve=True,
        )
    for i, (u, v) in enumerate(garnish):
        p(
            "seasoning_" + str(i),
            "cheese",
            ellipse(u, v, 0.057 * a, 0.042 * b, i * 57, n=8),
            grain=8,
        )
    if k == 21197:
        g("lemon", "cheese", 145, 157)
        p("wedge", "lemon", [122, 170, 159, 140, 168, 158, 150, 170], curve=True)


def clock(c, k):
    p, g = c.put, c.group
    if k == 8892:
        face = (117, 108, 34, 60, 8)
        hands = [(121, 72), (126, 161)]
        p(
            "stone",
            "setting",
            [36, 37, 204, 0, 201, 207, 32, 256],
            grain=14,
            curve=True,
            marks={"ledge": [-1, 1.6, 28, 251, 119, 222, 198, 202]},
        )
        p("surround", "setting", ellipse(118, 109, 48, 86, 9), grain=8, curve=True)
    elif k == 14974:
        face = (185, 112, 32, 49, 44)
        hands = [(196, 134), (212, 78)]
        p(
            "tower",
            "setting",
            [55, 189, 139, 66, 256, 66, 256, 189],
            grain=12,
            curve=True,
        )
        p("opening", "setting", [169, 156, 202, 142, 203, 189, 169, 189])
    elif k == 15073:
        face = (127, 126, 80, 75, 0)
        hands = [(127, 168), (127, 68)]
        for i, (l, r) in enumerate([(0, 54), (54, 128), (128, 198), (198, 256)]):
            p(f"panel_{i}", "setting", rect(l, 0, r, 256), curve=True)
        for i, x in enumerate([-33, 295]):
            p(f"side_clock_{i}", "setting", ellipse(x, 127, 80, 75), curve=True)
            p(f"side_face_{i}", "setting", ellipse(x, 127, 69, 63), curve=True)
        p("border", "setting", bar(0, 1, 256, 1, 4))
    else:
        face = (98, 112, 65, 39, 0)
        hands = [(86, 98), (149, 126)]
        p(
            "ceiling",
            "setting",
            rect(0, 32, 256, 224),
            grain=5,
            marks={
                "beam": [0, 9, 22, 43, 47, 130, 53, 220],
                "bar": [0, 5, 143, 210, 208, 70, 224, 35],
            },
        )
        p(
            "sign",
            "setting",
            [148, 140, 219, 140, 243, 201, 170, 202],
            marks={"number": [0, 3, 186, 161, 190, 182]},
        )
        p(
            "case",
            "setting",
            [46, 73, 144, 72, 179, 148, 168, 181, 32, 184, 17, 149],
            curve=True,
        )
    x, y, a, b, t = face
    g("clock", "setting", x, y)
    if k == 34826:
        c.surfaces["case"]["parent"] = "clock"
    g("dial", "clock", x, y)
    p("rim", "clock", ellipse(*face, n=32), curve=True)
    p("face", "dial", ellipse(x, y, a * 0.89, b * 0.89, t, n=32), curve=True, grain=3)
    for i in range(12):
        pts = []
        for r in [0.70, 0.84]:
            u, v = sin(i * pi / 6) * a * r, -cos(i * pi / 6) * b * r
            pts.extend(
                [
                    x + u * cos(t * pi / 180) - v * sin(t * pi / 180),
                    y + v * cos(t * pi / 180) + u * sin(t * pi / 180),
                ]
            )
        p(f"tick_{i}", "dial", bar(*pts, 2.7 if i % 3 == 0 else 1.9))
    for (u, v), key, w in zip(hands, ["hour", "minute"], [4, 2.7]):
        g(key, "dial", x, y)
        p(key, key, bar(x, y, u, v, w))
    p("hub", "dial", ellipse(x, y, 3, 3))


def giraffe(c, k):
    p, g = c.put, c.group
    if k == 11202:
        neck = [
            236,
            213,
            208,
            158,
            144,
            121,
            103,
            95,
            97,
            68,
            120,
            75,
            188,
            115,
            243,
            163,
            256,
            207,
            256,
            213,
        ]
        head = [
            47,
            96,
            57,
            86,
            91,
            72,
            113,
            77,
            122,
            106,
            104,
            134,
            76,
            170,
            48,
            172,
            49,
            137,
        ]
        face = (99, 100, 83, 124, 67, 167, 21, 12, 0)
        horns = [(68, 89, 55, 68), (81, 82, 76, 63)]
        ears = [(56, 104, 46, 87), (106, 89, 121, 65)]
        spots = [
            (122, 96),
            (150, 115),
            (172, 133),
            (197, 142),
            (206, 159),
            (223, 162),
            (184, 143),
            (156, 133),
            (127, 113),
            (218, 184),
            (237, 191),
            (85, 97),
            (67, 107),
            (58, 125),
            (66, 143),
            (94, 110),
        ]
    elif k == 31367:
        neck = [
            256,
            155,
            218,
            140,
            166,
            108,
            126,
            88,
            107,
            96,
            117,
            126,
            165,
            166,
            218,
            213,
            256,
            213,
        ]
        head = [
            86,
            84,
            110,
            83,
            130,
            90,
            117,
            119,
            90,
            128,
            50,
            154,
            39,
            148,
            58,
            122,
            65,
            102,
        ]
        face = (117, 99, 74, 107, 49, 146, 14, 9, -29)
        horns = [(79, 93, 85, 61)]
        ears = [(96, 100, 133, 82)]
        spots = [
            (132, 107),
            (150, 122),
            (168, 132),
            (187, 154),
            (214, 164),
            (231, 194),
            (248, 175),
            (198, 181),
            (166, 153),
            (140, 135),
            (242, 208),
            (101, 107),
            (77, 115),
            (65, 122),
            (85, 100),
            (90, 118),
        ]
        p(
            "wall",
            "setting",
            rect(0, 43, 256, 213),
            curve=True,
            marks={"seam": [-1, 2, 1, 97, 249, 100]},
        )
        p("brick", "setting", rect(0, 177, 256, 213), grain=6)
        p("fan", "setting", ellipse(-10, 128, 36, 56), curve=True)
    elif k == 68203:
        neck = [103, 104, 124, 88, 158, 124, 184, 174, 216, 230, 127, 230, 119, 164]
        head = [78, 81, 92, 57, 113, 54, 132, 69, 122, 111, 105, 129, 88, 117]
        face = (116, 100, 86, 88, 100, 114, 14, 13, 5)
        horns = [(95, 69, 98, 46), (112, 68, 111, 46)]
        ears = [(88, 85, 52, 59), (126, 82, 157, 62)]
        spots = [
            (115, 130),
            (127, 143),
            (147, 129),
            (157, 151),
            (134, 166),
            (156, 177),
            (176, 173),
            (141, 190),
            (161, 204),
            (182, 212),
            (133, 221),
            (201, 222),
            (111, 92),
            (120, 77),
            (99, 65),
            (105, 100),
        ]
        p("sky", "setting", rect(0, 25.5, 256, 45))
        p(
            "horizon",
            "setting",
            [0, 34, 85, 31, 120, 39, 256, 44, 256, 230, 0, 230],
            curve=True,
            grain=3,
        )
    else:
        neck = [
            213,
            48,
            201,
            50,
            169,
            72,
            124,
            97,
            101,
            115,
            110,
            150,
            155,
            118,
            213,
            91,
        ]
        head = [
            117,
            59,
            168,
            40,
            207,
            60,
            213,
            105,
            181,
            137,
            155,
            178,
            124,
            176,
            119,
            134,
            125,
            88,
        ]
        face = (164, 87, 146, 73, 141, 163, 22, 18, 32)
        horns = [(184, 52, 204, 4)]
        ears = [(162, 61, 115, 19)]
        spots = [
            (120, 107),
            (134, 100),
            (164, 94),
            (172, 113),
            (190, 84),
            (201, 93),
            (174, 61),
            (193, 63),
            (151, 125),
            (136, 146),
            (112, 113),
        ]
        for i, (x, y, u, v) in enumerate(
            [(40, 34, 213, 217), (84, -9, 217, 152), (42, 151, 142, 256)]
        ):
            p("rail" + str(i), "setting", bar(x, y, u, v, 30), curve=True)
        p("hand", "setting", [91, 256, 119, 229, 147, 226, 161, 256], curve=True)
    x, y, ex, ey, mx, my, mw, mh, ma = face
    g("giraffe", "setting", x, y)
    g("neck", "giraffe", x, y)
    p("neck", "neck", neck, curve=True, grain=6)
    g("head", "neck", x, y)
    for i, o in enumerate(horns):
        p("horn" + str(i), "head", bar(*o, 9), curve=True)
        p("tip" + str(i), "head", ellipse(*o[2:], 6, 6))
    for i, (xx, yy, u, v) in enumerate(ears):
        key = "ear_" + str(i + 1)
        g(key, "head", xx, yy)
        p(
            key,
            key,
            [xx, yy, xx + 4, yy - 12, u, v, u + 2, v + 8, xx - 8, yy + 3],
            soft=True,
            curve=True,
        )
    p("cheeks", "head", head, curve=True, soft=True, grain=7)
    for i, (u, v) in enumerate(spots):
        host = "head" if i >= 11 or k == 26988 else "neck"
        a = 5 if host == "head" else 9
        p(f"patch_{i}", host, ellipse(u, v, a, a * 0.73, 37 * i, n=6), soft=True)
    g("muzzle", "head", mx, my)
    p("nose", "muzzle", ellipse(mx, my, mw, mh, ma), curve=True)
    g("eye", "head", ex, ey)
    p("eye", "eye", ellipse(ex, ey, 5, 3.3, -20), curve=True)
    if k == 11202:
        p("bucket", "setting", [38, 172, 86, 174, 81, 213, 45, 213], curve=True)
    if k == 26988:
        p("cone", "setting", bar(115, 255, 135, 191, 12), curve=True)
        p("scoop", "setting", ellipse(125, 192, 16, 18), curve=True)


def laptop(c, k):
    p, g = c.put, c.group
    if k == 3483:
        case = [27, 32, 210, 32, 203, 122, 30, 122]
        screen = [52, 44, 184, 44, 182, 104, 54, 104]
        deck = [33, 121, 198, 121, 212, 215, 25, 215]
        keyboard = [38, 142, 196, 142, 206, 205, 30, 205]
        pad = None
        p("cord", "setting", bar(217, 41, 256, 66, 6))
    elif k == 8934:
        case = [37, 32, 160, 38, 151, 116, 47, 98]
        screen = [44, 32, 153, 44, 146, 107, 51, 91]
        deck = [47, 98, 151, 116, 130, 188, 7, 156]
        keyboard = [51, 104, 144, 122, 131, 153, 32, 131]
        pad = [54, 138, 96, 148, 88, 169, 42, 158]
        p("lamp", "setting", ellipse(176, 89, 44, 40), curve=True)
        p("drive", "setting", [150, 110, 190, 90, 207, 114, 167, 136], curve=True)
        p("camera", "setting", ellipse(168, 177, 36, 14), curve=True)
    elif k == 20481:
        case = [106, 51, 198, 54, 190, 135, 102, 120]
        screen = [111, 58, 192, 62, 185, 122, 106, 113]
        deck = [102, 120, 190, 135, 151, 160, 54, 137]
        keyboard = [98, 124, 181, 137, 163, 148, 82, 132]
        pad = [91, 135, 117, 141, 103, 146, 80, 140]
        p("desk", "setting", [0, 71, 256, 110, 256, 186, 0, 134], curve=True)
        p("books", "setting", rect(0, 45, 104, 122), grain=14, curve=True)
        for i in range(9):
            p("spine" + str(i), "setting", bar(0, 52 + i * 8, 99, 50 + i * 8, 2.5))
        p("mouse", "setting", ellipse(200, 166, 21, 10), curve=True)
        p("mug", "setting", rect(226, 114, 249, 154), curve=True)
    else:
        case = [116, 57, 197, 57, 196, 122, 111, 122]
        screen = [121, 62, 193, 62, 192, 117, 116, 117]
        deck = [111, 122, 196, 122, 200, 169, 106, 168]
        keyboard = [123, 127, 191, 127, 192, 147, 115, 147]
        pad = [141, 150, 166, 150, 165, 163, 140, 163]
        p("desk", "setting", rect(0, 123, 256, 202), curve=True, grain=5)
        for i, x in enumerate([31, 228]):
            p(
                "speaker" + str(i),
                "setting",
                bar(x, 82, x + (-1 if i else 1) * 10, 133, 18),
                curve=True,
            )
        p("mouse", "setting", ellipse(232, 162, 8, 9), curve=True)
        p("phone", "setting", [3, 137, 22, 130, 35, 151, 17, 162])

    def pt(a, u, v):
        return [
            round(
                (1 - v) * ((1 - u) * a[j] + u * a[j + 2])
                + v * ((1 - u) * a[j + 6] + u * a[j + 4]),
                2,
            )
            for j in [0, 1]
        ]

    g("laptop", "setting", *pt(deck, 0.5, 0.5))
    g("display", "laptop", *pt(case, 0.5, 1))
    p("frame", "display", case, curve=True)
    g("screen", "display", *pt(screen, 0.5, 0.5))
    p("panel", "screen", screen, curve=True, grain=5)
    p("base", "laptop", deck, curve=True)
    g("keyboard", "laptop", *pt(keyboard, 0.5, 0.5))
    p("keys", "keyboard", keyboard, curve=True, grain=7)
    for i in range(1, 6):
        p(
            f"row_{i}",
            "keyboard",
            bar(*pt(keyboard, 0, i / 6), *pt(keyboard, 1, i / 6), 0.78),
        )
    for i in range(1, 14):
        p(
            f"divider_{i}",
            "keyboard",
            bar(*pt(keyboard, i / 14, 0), *pt(keyboard, i / 14, 1), 0.63),
        )
    if pad:
        g("trackpad", "laptop", *pt(pad, 0.5, 0.5))
        p("pad", "trackpad", pad, curve=True)


def geometry(k, kind, bounds):
    c = Canvas(bounds)
    globals()[kind](c, k)
    s = c.scene()
    # A neutral support is fully covered in these views.
    if k in (34826, 31367, 15073, 68203):
        s["surfaces"]["field"] = {
            "parent": "setting",
            "depth": s["surfaces"]["field"]["depth"],
            "outline": s["surfaces"]["field"]["outline"],
            "tilt": False,
            "tone": {"base": [241, 237, 222]},
        }
    # Keep traced geometry within the original frame, including cut-off items.
    for name, o in s["surfaces"].items():
        if name in {"margin", "field"}:
            continue
        for j, v in enumerate(o["outline"]):
            o["outline"][j] = max(bounds[j % 2], min(bounds[2 + j % 2], v))
    return s


if __name__ == "__main__":
    skill = load_skill()
    guides = RUN / "guides"
    guides.mkdir(exist_ok=True, parents=True)
    for kind, ids in ROSTER.items():
        for k in ids:
            _, bounds = skill.reference(CACHE / f"{k}.jpg")
            p = geometry(k, kind, bounds)
            (guides / f"{k}.json").write_text(skill.dump(p))
