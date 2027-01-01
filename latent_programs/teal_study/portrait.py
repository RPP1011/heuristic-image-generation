"""A hand-specified revision of DreamLite2 plate 04. No image input or fitting."""

import random

from dream_sample.paint import Paint, color


def spot(s, name, rx, ry, x, y, gain, angle=0):
    s.setdefault("light", {})[name] = [x, y, rx, ry, angle]
    s["tone"][name] = color(gain)


def mark(s, name, width, gain, *coords):
    s.setdefault("marks", {})[name] = [width, *coords]
    s["tone"][name] = color(gain)


def setting(p):
    p.group("backdrop")
    p.box(
        -62,
        -5,
        308,
        362,
        "699fa2",
        dx=10,
        dy=5,
        grain=[1.35, 1.2, 14, 1.1],
        name="paper",
        light=[(33, 301, 78, 90, -4), (190, 162, 70, 110, 4), (60, 27, 40, 54, 2)],
    )
    p.group("woman", 125, 226)
    p.group("neck", 126, 222, "woman")
    s = p.soft(
        [
            (84, 165),
            (166, 163),
            (159, 202),
            (161, 222),
            (186, 236),
            (192, 259),
            (141, 301),
            (47, 282),
            (56, 239),
            (87, 226),
            (93, 206),
        ],
        "ba987b",
        dx=[91, 93, 88],
        dy=32,
        rounding=(-64, -15, -35),
        grain=[2.45, 0.74, 20, 1.15],
        name="throat",
    )
    spot(s, "head_shadow", 30, 12, 121, 194, [-68, -53, -36], 6)
    spot(s, "shadow_under_chin", 13, 5, 121, 202, -22, 8)
    spot(s, "hair_shadow", 8, 30, 91, 204, -37, 9)
    spot(s, "left_collarbone", 24, 12, 74, 234, -21, -3)
    spot(s, "diffuse", 25, 41, 146, 217, [12, 13, 11])
    spot(s, "bounce", 32, 10, 115, 261, [33, 20, 20], -4)
    spot(s, "peach", 10, 13, 119, 247, [9, 5, 5], -25)
    spot(s, "cast_left", 12, 17, 106, 221, [-22, -19, -18])
    spot(s, "neck_bounce", 13, 9, 140, 211, [21, 17, 16])
    spot(s, "under_ear", 8, 5, 171, 226, -38)
    spot(s, "decollete", 30, 10, 118, 246, -9)
    mark(s, "left_tendon", 2.4, 14, 103, 216, 109, 235, 115, 250)
    mark(s, "left_throat", 3.0, -12, 102, 220, 107, 240, 112, 252)
    mark(s, "clavicle", 2.2, [10, 2, 0], 74, 250, 86, 253, 98, 253, 109, 251)
    mark(s, "right_throat", 2, -10, 149, 219, 144, 239, 138, 253)
    mark(s, "right_clavicle", 2, [1, -10, -8], 148, 251, 158, 252, 170, 249)
    mark(s, "right_hair", 5, -26, 161, 204, 163, 221, 182, 231)
    p.group("blouse", 126, 272, "woman")
    s = p.soft(
        [
            (-63, 317),
            (-39, 286),
            (-10, 273.5),
            (6, 256.4),
            (17, 250),
            (31, 246.5),
            (50, 239),
            (62, 233),
            (65, 234),
            (69, 241),
            (80, 252),
            (94, 260),
            (108, 264),
            (125, 265.8),
            (143, 264),
            (158, 260),
            (169, 252),
            (179, 243),
            (184, 235),
            (187, 232.8),
            (204, 240),
            (220, 245.4),
            (233, 249.6),
            (249, 262),
            (265, 280),
            (309, 316),
            (302, 376),
            (-48, 374),
        ],
        "215c6b",
        dx=[15, 26, 24],
        dy=5,
        grain=[1.7, 0.53, 82, 1.65],
        name="silk",
    )
    spot(s, "left_sleeve", 19, 44, 15, 316, [-6, -13, -18], -23)
    spot(s, "right_sleeve", 17, 35, 240, 331, [-5, -10, -10], 16)
    spot(s, "shoulder", 34, 13, 203, 241, 9, 16)
    spot(s, "chest", 100, 43, 113, 324, 3)
    spot(s, "far_shoulder", 34, 20, 72, 251, -5)
    mark(s, "collar", 1.15, -7, 62, 234, 78, 252, 102, 264, 125, 267, 155, 262, 173, 251, 186, 233)
    mark(s, "stitch", 0.44, 3.3, 61, 236, 77, 254, 101, 266, 125, 269, 155, 264, 175, 252, 187, 234)
    for i, (w, value, path) in enumerate(
        [
            (3.4, -20, [26, 285, 33, 308, 37, 345, 46, 360]),
            (1.12, -21, [31, 293, 34, 318, 36, 344, 40, 357]),
            (2.1, 8, [37, 301, 41, 322, 42, 337]),
            (3, -21, [1, 288, 15, 307, 30, 335, 39, 359]),
            (1.6, -14, [9, 299, 21, 320, 28, 337]),
            (4.1, -16, [8, 355, 3, 329, -5, 317]),
            (1.6, 7, [21, 278, 26, 299, 29, 313]),
            (3, -10, [40, 339, 57, 333, 71, 334]),
            (1.2, -14, [39, 349, 48, 337, 59, 335]),
            (1.5, -5, [12, 254, 23, 270, 28, 284]),
            (2.5, -9, [46, 244, 51, 264, 54, 293]),
            (2.2, 4, [56, 240, 62, 258, 65, 282]),
            (2.8, -4, [80, 255, 86, 285, 89, 321]),
            (3.8, 4, [92, 265, 97, 287, 99, 304]),
            (1.8, -5, [189, 238, 185, 257, 187, 275]),
            (1.35, -6, [195, 243, 191, 256, 190, 273]),
            (4.2, -7, [207, 247, 211, 265, 214, 281]),
            (1.1, -13, [213, 255, 217, 282, 218, 313]),
            (3, -12, [218, 262, 219, 294, 221, 328]),
            (1.4, -18, [218, 306, 222, 326, 219, 356]),
            (2.4, 7, [213, 291, 215, 321, 216, 338]),
            (3, -9, [237, 255, 226, 278, 224, 302]),
            (1.5, -19, [247, 278, 238, 296, 227, 313, 224, 326]),
            (1.7, -15, [217, 358, 221, 344, 228, 337]),
        ]
    ):
        mark(s, "fold_" + str(i), w, value, *path)


def hair(p):
    p.group("waves", 126, 92, "head")
    s = p.soft(
        [
            (61, 135),
            (57, 113),
            (59, 95),
            (65, 85),
            (74, 65),
            (84, 54),
            (95, 48),
            (108, 41),
            (125, 35.7),
            (133, 37.4),
            (140, 41.3),
            (154, 42.5),
            (163, 47.9),
            (170, 58),
            (180, 70),
            (188, 90),
            (194, 107),
            (190, 126),
            (190, 146),
            (193, 164),
            (201, 190),
            (200, 203),
            (193, 217),
            (197, 222),
            (202, 224),
            (192, 227),
            (187, 226),
            (182, 230),
            (171, 227),
            (164, 224),
            (160, 215),
            (159.7, 201),
            (159, 179),
            (140, 158),
            (103, 164),
            (94, 185),
            (93, 211),
            (89, 224),
            (82, 229),
            (67, 231),
            (56, 228),
            (54, 226),
            (48, 226),
            (40, 215),
            (49, 216),
            (47.6, 203),
            (49, 184),
            (51, 166),
            (58, 150),
        ],
        "141313",
        dx=9,
        dy=3,
        grain=[2.7, 0.51, 92, 1.68],
        name="brunette",
    )
    spot(s, "back_lit_left", 10, 32, 53, 188, 12)
    spot(s, "back_lit_right", 8, 34, 188, 177, 17, -18)
    spot(s, "behind_neck", 15, 28, 103, 196, -15)
    spot(s, "behind_jaw", 11, 24, 156, 199, -19)
    spot(s, "crown", 50, 23, 149, 50, 10)
    flows = [
        [64, 126, 57, 157, 54, 184, 56, 207, 47, 220],
        [61, 139, 65, 165, 60, 196, 54, 215, 44, 218],
        [69, 140, 62, 175, 70, 201, 58, 220, 43, 216],
        [75, 153, 80, 191, 79, 208, 66, 222, 47, 222],
        [77, 154, 80, 180, 87, 205, 77, 221, 57, 224],
        [92, 177, 87, 193, 88, 207, 84, 217, 73, 225],
        [189, 130, 186, 153, 193, 176, 198, 197, 191, 214],
        [186, 144, 184, 163, 190, 186, 190, 208, 196, 220],
        [181, 150, 176, 164, 184, 192, 185, 211, 197, 223],
        [172, 153, 172, 180, 175, 201, 185, 222, 202, 223],
        [166, 161, 162, 186, 167, 201, 176, 217, 184, 226],
        [164, 172, 161, 188, 164, 210, 170, 222, 178, 226],
    ]
    rng = random.Random(19)
    for i, line in enumerate(flows):
        mark(s, "wave_" + str(i), 1.45, rng.choice([-9, -6, 10, 14]), *line)
        for j in range(4):
            x = rng.uniform(-3, 3)
            mark(
                s,
                f"strand_{i}_{j}",
                rng.uniform(0.21, 0.7),
                rng.uniform(-13, 22),
                *[v + x + rng.uniform(-1.1, 1.1) for v in line],
            )
    for coords in [
        [(63, 123), (60, 164), (39, 174), (53, 218)],
        [(59, 145), (29, 206), (65, 202), (49, 221)],
        [(182, 137), (207, 186), (200, 208), (189, 221)],
        [(62, 173), (61, 222), (53, 224), (37, 211)],
        [(132, 40), (84, 29), (69, 82), (56, 103)],
        [(138, 44), (169, 27), (180, 91), (198, 103)],
    ]:
        for j in range(2):
            strand = [(a + rng.uniform(-4, 4), b + rng.uniform(-4, 4)) for a, b in coords]
            p.line(
                strand,
                rng.uniform(0.32, 0.56),
                rng.choice(["433939", "3d3d39", "323130"]),
                grain=0,
                taper=0.91,
            )


def ears(p):
    for name, pts, base, inner, edge in [
        (
            "left",
            [
                (82, 134),
                (73, 127),
                (69, 120),
                (65, 121),
                (65, 130),
                (68, 139),
                (72, 149),
                (78, 158),
                (85, 157),
            ],
            "795747",
            [68, 125, 71, 134, 74, 141, 78, 147],
            [65, 124, 68, 136, 71, 145, 76, 153],
        ),
        (
            "right",
            [
                (173, 133),
                (179, 128),
                (183, 119),
                (185.9, 117.5),
                (186.5, 125),
                (184.8, 132),
                (183.1, 141),
                (181, 151.5),
                (176, 156.5),
                (171, 157),
                (169, 151),
            ],
            "cda692",
            [185, 121, 182, 131, 178, 136, 175, 143],
            [186, 120, 185, 129, 183, 140, 179, 151, 174, 154],
        ),
    ]:
        p.group(name + "_ear", pts[0][0], pts[0][1], "head")
        s = p.soft(pts, base, dy=34, grain=2.6, name="pinna")
        mark(s, "concha", 1.65, -49, *inner)
        mark(s, "helix", 0.8, 22, *edge)
        mark(s, "fold", 0.7, -18, *[v + 1.8 for v in inner])


def complexion(p):
    p.active = "head"
    s = p.soft(
        [
            (80, 118),
            (83, 105),
            (88, 98),
            (105, 86),
            (121, 81),
            (134, 78.8),
            (149, 83),
            (160, 90),
            (166.5, 102),
            (171, 116),
            (174, 132),
            (173, 152),
            (171, 166),
            (168.7, 176),
            (162.9, 186),
            (154, 193.3),
            (138, 201.9),
            (129, 204.2),
            (120, 203.3),
            (108, 197.3),
            (97, 189.4),
            (90, 181),
            (86, 173),
            (83, 160),
            (81.1, 152),
            (79.5, 138),
        ],
        "c99d87",
        dx=[82, 84, 90],
        dy=[-5, 1, -14],
        rounding=([-147, -89, -108], [-40, -40, -65], [-56, -51, -40]),
        grain=[2.55, 0.61, 22, 1.08],
        name="skin",
    )
    spot(s, "forehead", 22, 16, 128, 100, [13, 15, 19])
    spot(s, "brow_light", 9, 13, 144, 102, [4, 9, 13])
    spot(s, "left_temple", 9, 14, 84, 105, [-25, -19, -19])
    spot(s, "right_temple", 5, 19, 175, 114, -24)
    spot(s, "left_cheek", 10, 14, 104, 149, [36, 27, 28], -13)
    spot(s, "cheek_blush", 13, 9, 99, 148, [10, -4, 4], -27)
    spot(s, "high_cheek", 12, 10, 155, 147, [13, 4, 14])
    spot(s, "high_cheekbone", 10, 6, 160, 148, [5, 8, 11])
    spot(s, "jaw_plane", 9, 12, 101, 186, -10, -35)
    spot(s, "jaw_shadow", 6, 11, 115, 197, [-16, -13, -10], -55)
    spot(s, "mouth_bounce", 9, 10, 152, 182, [1, 3, -5])
    spot(s, "chin", 8, 6, 135, 194, [14, 20, 21])
    mark(s, "jaw_edge", 1.8, -19, 90, 179, 101, 192, 119, 203, 133, 204, 151, 195, 164, 182)
    mark(s, "hairline_shadow", 3.25, -33, 82, 103, 94, 92, 108, 83, 129, 79, 143, 79, 162, 87, 171, 101)
    mark(s, "root", 1.14, -27, 80, 110, 84, 98, 104, 84, 129, 78, 149, 81, 164, 90, 173, 107)
    return s


def make():
    p = Paint(seed=2024)
    scale = 256 / 356
    p.groups["world"] = {"pivot": [0, 0], "shift": [56 * scale, 0], "scale": scale}
    setting(p)
    p.group("head", 127, 146, "woman")
    hair(p)
    ears(p)
    s = complexion(p)
    structure(s)
    eyes(p, s)
    finish_skin(s)
    parting(p, s)
    soften(p, s)
    refine(p, s)
    return p.data()


def structure(s):
    # Round cheeks, directional light from camera right.
    spot(s, "lit_jaw", 12, 17, 146, 191, [14, 16, 11], 21)
    spot(s, "jaw_bounce", 4, 13, 95, 181, 12, -25)
    spot(s, "cheek_plane", 4, 15, 85, 131, [11, 12, 10])
    spot(s, "cheek_hollow", 8, 8, 91, 164, [-15, -9, -6])
    spot(s, "forehead_bounce", 24, 6, 124, 111, 6)
    spot(s, "zygomatic", 8, 6, 158, 146, 8)
    spot(s, "upper_lip_plane", 7, 6, 141, 164, [15, 16, 16])
    spot(s, "chin_center", 5, 4, 130, 192, [8, 2, 4])
    # Bridge, alae, tip and columella share the cheek material. Broad
    # half-tones set volume before the narrow ridges define the silhouette.
    spot(s, "nasal_plane", 5.6, 18, 119.5, 141, [-43, -51, -48], 1)
    spot(s, "radix_left", 3, 7, 122.5, 132, -17, -9)
    spot(s, "dorsum", 2.65, 11, 130.5, 134, [24, 25, 26], 2)
    spot(s, "specular", 1.54, 4, 129.7, 127, [10, 17, 15], 5)
    spot(s, "side_light", 5, 9, 135, 144, 8)
    mark(s, "bridge_half_tone", 1.2, -8, 126, 126, 125.8, 134, 127.5, 143)
    spot(s, "tip", 4.3, 3.6, 132, 153, 24, -5)
    spot(s, "tip_highlight", 1.9, 1.2, 133, 152.6, 14)
    spot(s, "left_ala", 3.8, 3.1, 120.2, 154, 14)
    spot(s, "left_wing", 3.7, 4.2, 115, 154, [-24, -22, -19])
    mark(s, "left_alar_crease", 0.94, -23, 118, 149.1, 116.15, 152.5, 116.5, 157.5, 119.4, 159.6)
    mark(s, "right_alar_crease", 0.85, -13, 141.5, 152.2, 142.1, 155.5, 138.9, 157.7)
    spot(s, "right_ala", 2.6, 1.8, 139, 155.2, 8)
    spot(s, "lower_septum", 5, 3.6, 126, 161, [-35, -31, -28], 9)
    mark(s, "nose_floor", 1.81, [-28, -23, -21], 119, 160, 124, 158.2, 128.5, 160, 132.2, 161)
    mark(s, "left_nostril", 0.83, -21, 120.6, 158.1, 122.6, 157.3, 124.7, 157.9)
    mark(s, "right_nostril", 0.83, [-62, -57, -45], 135, 158.7, 136.6, 157.9, 138.5, 157.8)
    mark(s, "alar_edge", 0.57, -17, 135.4, 159.5, 139.8, 157.6, 142.5, 155.5)
    mark(s, "philtrum_left", 2.6, -14, 122, 162, 124, 166, 124.3, 170)
    mark(s, "philtrum_right", 1.26, 12, 130.9, 163, 132.8, 167, 133.5, 169)
    # Smile folds vary in width. The near one catches much more reflected light.
    mark(s, "mouth_plane", 4.5, [-24, -28, -24], 112, 159, 114, 168, 118, 174)
    mark(s, "cheek_crease_right", 1.94, [-28, -37, -33], 145.4, 154, 150, 158.7, 154, 162, 157, 166)
    mark(s, "dimple_right", 0.86, -23, 151, 159, 155.7, 163, 157.5, 168)
    mark(s, "cheek_crease_left", 1.55, -15, 113, 154, 106, 160, 101.5, 167, 103, 174)
    mark(s, "left_cheek_lip", 1.8, 14, 111, 155, 104, 162, 99, 170)
    spot(s, "left_cheek_turn", 4, 4, 103, 166, [-5, 3, 0])
    spot(s, "lip_shadow", 8, 3, 127.3, 182.8, [-40, -43, -39], 2)
    spot(s, "mouth_left", 4.7, 2.5, 115, 175.3, [-15, -24, -16], 28)
    # A soft vermilion edge to the lower lip, and a thinner, darker upper lip.
    mark(s, "lower_lip", 2.42, [6, -48, -22], 118, 176, 125, 178, 131, 178.4, 136, 177.5, 143, 174.8)
    mark(s, "lower_lip_roll", 1.68, [24, 3, 10], 125.3, 176.7, 130.3, 177.2, 136.4, 176.6, 140.3, 175.4)
    mark(s, "lip_gloss", 0.58, [20, 18, 19], 128, 177.1, 132, 177, 135, 176.3)
    mark(
        s,
        "upper_lip",
        1.85,
        [-41, -60, -43],
        113.2,
        172.2,
        121,
        171.9,
        125,
        171.1,
        129,
        171.9,
        134,
        171.1,
        140,
        171.7,
        147.4,
        171.5,
    )
    mark(s, "left_upper", 1.05, [-8, -9, -3], 113, 172.5, 119.5, 172.7, 124.5, 172.2)
    mark(
        s,
        "mouth_divide",
        0.85,
        [-33, -39, -37],
        110.4,
        172.1,
        116,
        173.7,
        122,
        174,
        127,
        174.2,
        130,
        174.5,
        136,
        174.1,
        141,
        173.3,
        148,
        171.9,
        151,
        170.8,
    )
    mark(s, "shadowed_corner", 1.1, -24, 110.6, 172.1, 112, 173, 115, 173.3)
    mark(s, "left_corner", 0.75, -33, 108.7, 170.9, 110, 172.4, 111.7, 172.9)
    mark(s, "right_corner", 0.93, -27, 148.2, 171.3, 150.2, 170.9, 152.2, 169.6)
    spot(s, "lower_left", 2.85, 2.6, 120, 178, [-15, -12, -11])
    spot(s, "lower_right", 1.1, 0.93, 136.6, 177.1, [13, 17, 20])
    for i, x in enumerate([121, 125, 128, 131, 135, 139]):
        spot(s, "lip_detail_" + str(i), 0.29, 1.4, x, 176.6, 7 if i % 2 else -10, -7)


def eyes(p, s):
    spot(s, "left_orbit", 10.4, 6.8, 105, 131, [-54, -51, -45])
    spot(s, "right_orbit", 10.9, 6.8, 150, 129, [-64, -64, -56])
    spot(s, "left_inner", 5.3, 6.1, 115.2, 125, -37, 10)
    spot(s, "right_inner", 4, 5, 140.3, 124, -29, 20)
    spot(s, "left_canthus", 3, 3.55, 95, 130, -19)
    spot(s, "right_canthus", 3, 3, 160.4, 129, -16)
    mark(s, "left_contour", 1.65, [-16, -19, -13], 97, 134.5, 102.5, 136.9, 109, 137.6, 114.8, 136.2)
    mark(s, "right_contour", 1.95, [-14, -23, -18], 141.1, 135.4, 147, 136.8, 152.1, 136.6, 158.2, 135.2)
    mark(s, "left_bag", 1.28, 10, 101, 134.1, 107, 135.5, 112, 135, 115, 133.5)
    mark(s, "right_bag", 1.33, 17, 142, 133, 149, 134, 155, 133.2, 158, 132)
    mark(s, "left_rim", 0.69, -13, 95.1, 131, 102, 133.7, 109, 134.2, 114.7, 132.3)
    mark(s, "right_rim", 0.75, -22, 141, 131.4, 148, 132.2, 153, 132.3, 159, 130.7)
    mark(s, "left_fold", 0.85, -27, 94, 128, 98.4, 125.3, 104.4, 124.3, 110, 125, 113.3, 126.5)
    mark(s, "right_fold", 0.88, -33, 141.3, 126.6, 146, 124, 152, 123.7, 157.5, 124.9, 161.5, 128)
    mark(s, "left_lid", 1.13, 20, 99.6, 123.3, 104, 122.9, 110.1, 123.9, 113.1, 125.6)
    mark(s, "right_lid", 1.05, 26, 145, 122.8, 151.8, 122.3, 157.8, 124)
    # Eyebrow volumes, tapers and hairs.
    mark(s, "left_brow", 1.93, [-82, -66, -57], 96, 117.3, 101.5, 117.6, 109, 119.1, 115, 120.6)
    mark(s, "right_brow", 1.78, [-86, -72, -62], 140, 120.4, 146, 118.7, 155.6, 116.6, 160, 116.5)
    mark(s, "left_arch", 0.91, -36, 87.4, 120.3, 92.4, 118, 96, 117.3, 101, 118, 109.6, 119.7)
    mark(s, "right_arch", 1.11, -42, 142, 120.2, 153, 117.6, 160, 116.7, 166.6, 119.7)
    mark(s, "brow_tip", 0.57, -18, 165.8, 119.3, 168.5, 121.3)
    mark(s, "brow_tip_dark", 0.68, -18, 85.4, 121.3, 89, 119.7, 94, 118)
    rng = random.Random(164)
    for j, (start, side) in enumerate([(115, -1), (139, 1)]):
        for i in range(24):
            t = rng.random()
            x = start + t * side * 21
            y = 120.6 - 3.2 * t + rng.uniform(-1, 1)
            mark(
                s,
                f"brow_{j}_{i}",
                0.26,
                rng.uniform(-24, 6),
                x,
                y + 1,
                x + side * 1.6,
                y - 0.6,
                x + side * 3.7,
                y - 1.4,
            )
    mark(s, "left_lash", 1.45, -39, 93.5, 131, 100, 127.7, 105, 126.9, 110, 127.4, 115, 131.3)
    mark(s, "right_lash", 1.33, -48, 140, 130.2, 145, 126, 150, 125.7, 155, 126.1, 160, 128.6, 162, 130)
    for side, x, y in [("left", 105.55, 129.54), ("right", 149.7, 128.63)]:
        left = side == "left"
        p.group("head_" + side + "_eye", x, y, "head")
        if left:
            outline = [
                (96, 131.2),
                (100, 128.5),
                (103.2, 126.9),
                (108, 127),
                (111.5, 128.6),
                (114.6, 131.6),
                (108.5, 133.1),
                (102.6, 132.3),
            ]
            upper = [(94, 131.8), (100, 125.8), (109, 124), (116, 132)]
            base = "988d80"
        else:
            outline = [
                (140.1, 130.9),
                (143.3, 127.5),
                (147.5, 125.6),
                (153.3, 125.8),
                (157.3, 126.8),
                (160.7, 129.4),
                (156.5, 131.41),
                (151.3, 132),
                (145.3, 131.54),
            ]
            upper = [(140, 131), (144, 123.7), (156, 123.1), (161.3, 129.3)]
            base = "ac9e97"
        globe = p.soft(outline, base, dy=13, rounding=(-164, -111, 0), grain=2.1, name="sclera")
        spot(globe, "reflected_light", 1.9, 1.6, x + 5.2, y + 1, 43)
        spot(globe, "dusk", 2.1, 2.5, x + 8.4, y, [-24, -20, -19] if not left else [3, 5, 4])
        spot(globe, "lower", 5, 1.25, x, y + 3.9, [-32, -36, -36])
        mark(globe, "shade", 1.15, -32, *[v for xy in outline[1:5] for v in xy])
        spot(globe, "tear_duct", 2, 1.3, x + (-9 if left else 9), y + 2, [-21, -39, -38])
        iris = p.soft(
            [
                (x - 4.6, y - 1.5),
                (x - 3.2, y - 2.7),
                (x + 1.5, y - 3),
                (x + 4.35, y - 2),
                (x + 4.16, y + 0.6),
                (x + 2.7, y + 2.75),
                (x, y + 3.4),
                (x - 3.55, y + 2.41),
            ],
            "433831",
            dy=25,
            grain=2.5,
            name="iris",
        )
        spot(iris, "limbus", 3.6, 2.8, x, y, -13)
        spot(iris, "pupil", 1.81, 1.86, x, y - 0.6, -22)
        spot(iris, "underlight", 2.3, 0.83, x + 0.15, y + 2, 21)
        spot(iris, "catchlight", 0.81, 0.93, x + 1.65, y - 0.98, [141, 143, 147])
        spot(iris, "window", 0.62, 0.7, x - 2.3, y - 1, 33)
        p.line(upper, 1.1, "382721" if left else "462b25", taper=0.78, grain=2.1)


def finish_skin(s):
    # Diffuse cool fill reflected by the wall, then the narrower highlights
    # of the lids and the wet edge of the lip.
    spot(s, "left_fill", 17, 32, 103, 132, [-2, 11, 12])
    spot(s, "eyebrow_reflection", 10, 4.6, 115, 116, [16, 25, 27])
    spot(s, "orbital_ridge", 6, 3, 94, 120, [7, 8, 16])
    spot(s, "eye_corner_bounce", 5, 7, 114, 131, [9, 16, 21])
    spot(s, "right_specular", 4, 7, 160, 119, 15)
    spot(s, "bridge_light", 3, 10, 126.7, 128, 21)
    spot(s, "upper_right_fill", 3.3, 5, 140.7, 126, 17)
    spot(s, "high_nose", 5, 8, 133, 131, 11)
    spot(s, "inner_eyelid", 4, 3, 143.3, 126, 12)
    spot(s, "orbital_right", 5.5, 2, 147.8, 135.4, [-12, -21, -15], 5)
    spot(s, "orbital_left", 5.5, 2.3, 103.8, 138, [-14, -18, -17], 13)
    spot(s, "cheek_right_fill", 4.6, 4.6, 162, 135, 13)
    spot(s, "nose_cool_shadow", 4, 3.7, 121, 153, [-6, 0, 1])
    spot(s, "right_nose_fold", 2.7, 2, 139, 157, [1, 0, 2])
    spot(s, "nose_dark", 4, 1.7, 128, 162, [-13, -18, -18], 12)
    spot(s, "deep_left", 4.8, 10, 111, 160, [1, 5, -1])
    spot(s, "cheek_hollow_dark", 8, 5, 102, 164, [-16, -14, -14])
    spot(s, "mouth_lit_corner", 3.1, 4, 102.8, 174, 17)
    spot(s, "left_smile", 3.5, 3, 109.4, 170, -9)
    spot(s, "smile_ridge_right", 3, 3, 153.5, 169, -16)
    spot(s, "smile_turn", 4, 6, 151, 159, [-11, -13, -9], -37)
    mark(s, "smile_light", 1.34, 18, 148, 158, 152, 161, 155, 165)
    mark(s, "smile_plane", 0.86, [-12, -8, -5], 145, 154, 148, 157, 152, 162)
    spot(s, "cheek_turned", 6, 10, 93, 175, [-9, -8, 0])
    spot(s, "reflected_teal", 24, 10, 134, 187, [-6, 0, 11])
    spot(s, "cool_jaw", 21, 10, 114, 189, [-4, -3, 5])
    spot(s, "left_upper_light", 7, 2.3, 117, 170, [18, 33, 36], 4)
    spot(s, "lip_tint", 8, 3.4, 120, 175, [-3, 10, 17])
    spot(s, "upper_light", 14, 1.7, 133, 169, 16)
    spot(s, "lip_side", 3, 2, 144, 171, [9, 14, 18])
    mark(
        s, "upper_lip_edge", 0.57, [-16, -19, -12], 119, 171.1, 125, 170.4, 129, 171.1, 134, 170.2, 143, 171.5
    )
    spot(s, "lip_tint_right", 8, 2, 133, 177, [-22, 0, 15])
    mark(s, "lip_relief", 0.8, -17, 120, 180.5, 128, 182.8, 134, 182, 140, 180.3)
    mark(s, "mouth_line", 0.43, -26, 114, 173.7, 121, 174.4, 131, 174.4, 138, 174, 143, 172.9)
    mark(s, "nose_dimple", 0.78, -15, 118, 151, 117, 155, 118, 158)
    mark(s, "glint", 0.79, 20, 130.3, 152.8, 133.6, 152.9, 136, 154.3)
    mark(s, "lower_lid_right", 0.61, -21, 142, 134.6, 148, 136.2, 155, 134.6)
    mark(s, "lash_reflection_right", 0.69, 18, 142, 132.5, 148.1, 133, 155.5, 132.6, 159, 131.4)
    mark(s, "lash_reflection_left", 0.71, 12, 98, 132.6, 105, 133.6, 111, 133.4)
    mark(s, "eye_bag_left", 0.72, -12, 96.2, 135, 102, 137.7, 110.8, 138, 114.2, 136.2)
    mark(s, "eye_bag_right", 0.62, -10, 140, 137, 146.1, 138.1, 155.5, 137.2, 159, 135.1)
    mark(s, "right_brow_lit", 0.83, 21, 149, 120, 158, 118.6, 163, 118.4)
    mark(s, "left_brow_lit", 0.87, 10, 97, 119.8, 102, 120.4, 109, 122)
    mark(s, "lower_lash_left", 0.69, -12, 99.2, 132, 106, 133, 112, 132.3)
    mark(s, "upper_lash_left", 1.2, -21, 94.4, 130.4, 98, 127.6, 103, 126.4)
    mark(s, "upper_lash_right", 0.81, -32, 155, 125.8, 158.2, 127.4, 160.7, 129.4)
    rng = random.Random(387)
    for j, (x, side) in enumerate([(98, -1), (156, 1)]):
        for i in range(7):
            u = x + side * rng.uniform(-2.3, 2.5)
            y = 127.6 + (u - x) * 0.71 * side
            mark(
                s,
                f"lash_{j}_{i}",
                0.33,
                rng.uniform(-23, -8),
                u,
                y + 1,
                u + side * 1.7,
                y - 0.3,
                u + side * 2.4,
                y - 1.7,
            )
    # Discrete imperfections, each attached to the skin.
    for j, (x, y, rad, v) in enumerate(
        [
            (127, 92, 0.7, -13),
            (119, 103, 0.84, -9),
            (140, 145, 0.8, -12),
            (151, 148, 1.1, -8),
            (108, 146, 0.53, -8),
            (107.7, 164, 0.67, -16),
            (147, 154, 0.42, -19),
            (95, 154, 0.9, -10),
            (116, 158, 0.66, -15),
            (162, 147, 0.6, -8),
            (103, 172, 0.7, 13),
            (117, 167, 0.51, -14),
            (133.1, 180, 0.44, -15),
        ]
    ):
        spot(s, f"freckle_{j}", rad, rad, x, y, v)


def parting(p, s):
    rng = random.Random(61)
    hair = p.surfaces["waves_brunette"]
    spot(hair, "temple", 13, 15, 74, 103, -8)
    spot(hair, "crown_left", 15, 9, 105, 58, 9, -32)
    spot(hair, "right_highlight", 12, 12, 151, 65, 15, 29)
    spot(hair, "temple_highlight", 6, 25, 168, 77, 9, -28)
    spot(hair, "sunlit_tips", 8, 12, 190, 194, 8)
    spot(hair, "reflected_skin", 7, 5, 130, 76, [58, 39, 25])
    mark(hair, "part", 1.51, [67, 59, 56], 133, 79, 136.3, 73.3, 141.4, 65, 142.5, 59)
    mark(hair, "roots", 3, [21, 16, 10], 134, 79, 137, 74, 141, 69)
    mark(hair, "part_glint", 0.65, [27, 21, 16], 131.6, 79, 134.9, 75.7, 136.3, 71.3)
    mark(hair, "right_lobe", 1.76, -26, 146, 46, 146, 52, 143.3, 60, 142.4, 67)
    mark(hair, "left_lobe", 1.91, -21, 139.3, 43, 140.7, 57, 137.7, 66, 133.1, 71)
    flows = [
        [138, 43, 125, 38, 112, 41, 83, 57, 65, 93, 60, 99],
        [139, 50, 126, 42, 109, 47, 88, 62, 74, 82, 63, 111],
        [135, 54, 125, 47, 107, 50, 81, 76, 71, 99],
        [139, 60, 132, 51, 119, 50, 100, 61, 75, 88, 60, 104],
        [138, 62, 130, 57, 118, 56, 85, 79, 64, 105],
        [137, 67, 131, 60, 116, 62, 97, 72, 76, 94, 69, 112],
        [132, 71, 126, 68, 114, 69, 91, 83, 74, 105, 78, 133],
        [130, 75, 117, 74, 103, 82, 86, 94, 79, 114],
        [146, 50, 154, 47, 163, 50, 175, 65, 190, 100],
        [144, 54, 156, 51, 167, 58, 177, 73, 185, 95],
        [145, 60, 155, 59, 167, 66, 177, 81, 194, 109],
        [144, 65, 152, 65, 162, 70, 176, 89, 188, 109],
        [141, 69, 152, 69, 165, 77, 178, 99, 183, 117],
        [139, 73, 150, 74, 164, 84, 176, 102, 180, 119],
        [138, 77, 147, 77, 160, 84, 170, 98, 176, 115],
    ]
    for i, coords in enumerate(flows):
        mark(hair, f"crest_{i}", 1.52, (-9, 7, -10, 11, 4)[i % 5], *coords)
        for j in range(5):
            dy = rng.uniform(-2.65, 2.65)
            delta = [v + rng.uniform(-1.4, 1.4) + (dy if k % 2 else 0.3 * dy) for k, v in enumerate(coords)]
            mark(hair, f"lock_{i}_{j}", rng.uniform(0.23, 0.86), rng.uniform(-17, 18), *delta)
    mark(hair, "gloss", 1.65, [9, 11, 17], 90, 62, 107, 52, 119, 51, 131, 54)
    mark(hair, "gloss2", 1.28, [16, 16, 20], 99, 72, 114, 62, 121, 64)
    mark(hair, "gloss3", 1.47, [19, 22, 27], 150, 69, 157, 70, 162, 74)
    mark(hair, "scattered", 0.59, 17, 180, 141, 177, 163, 184, 186, 181, 201)
    # Soften the boundary on both sides of the part and add irregular roots.
    mark(
        hair,
        "forehead_bounce",
        2,
        [74, 52, 41],
        91,
        96,
        105,
        86,
        118,
        82.2,
        132,
        79.6,
        147.3,
        83,
        159,
        90,
        166,
        102,
    )
    mark(
        s,
        "fringe",
        2.1,
        [-39, -29, -20],
        83,
        105,
        88,
        99,
        102,
        88,
        120,
        81.3,
        132,
        79.4,
        147,
        82.8,
        160,
        89.6,
        168,
        103,
    )
    mark(s, "right_sideburn", 1.4, [-31, -32, -23], 166.9, 101, 171, 118, 174.1, 129, 174.6, 138)
    mark(s, "temple_left", 1.55, -27, 83, 104, 80, 119, 79, 136)
    for j in range(10):
        t = rng.uniform(-2.3, 1.3)
        mark(
            s,
            f"hairline_{j}",
            rng.uniform(0.19, 0.66),
            rng.uniform(-15, -3),
            87,
            101 + t,
            104,
            86 + t,
            120,
            81 + t,
            133,
            79 + t,
            150,
            84 + t,
            164,
            97 + t,
        )


def soften(p, s):
    hair = p.surfaces["waves_brunette"]
    back = p.surfaces["backdrop_paper"]
    # The existing distance falloff gives the distant layer a soft edge at
    # the hair silhouette. The hair side receives a little turquoise light.
    back["shadow_from"] = "woman"
    back["tone"]["contact"] = [-25, -36, -36]
    spot(back, "lit_left", 45, 101, 60, 147, 6)
    spot(back, "falloff_right", 45, 35, 194, 23, -4)
    hair["tone"]["forehead_bounce"] = [48, 35, 26]
    hair["tone"]["part"] = [43, 42, 38]
    hair["tone"]["reflected_skin"] = [61, 47, 35]
    for side, coords in [
        (
            "crown",
            [
                57.8,
                108,
                61,
                93,
                73,
                66,
                84,
                54,
                106,
                42,
                124,
                35.7,
                139,
                40,
                153,
                42,
                164,
                48,
                173,
                60,
                181,
                70,
                188,
                90,
                193,
                109,
            ],
        ),
        ("left", [58, 118, 61, 138, 58, 151, 50, 170, 46, 198, 49, 215, 41, 216]),
        ("right", [194, 108, 190, 131, 190, 145, 195, 170, 201, 190, 199, 208, 194, 216, 198, 222, 202, 224]),
    ]:
        mark(hair, "rim_" + side, 1.4, [26, 38, 37], *coords)
    for key in hair["marks"]:
        if key.startswith(("crest_", "wave_", "gloss", "strand_")):
            hair["tone"][key] = [0.54 * v for v in hair["tone"][key]]
    spot(hair, "low_left", 3.6, 22, 52, 179, [21, 27, 27], 6)
    spot(hair, "temple_turn", 4.3, 21, 62, 137, [9, 16, 15])
    spot(hair, "low_right", 3, 23, 193, 201, [10, 13, 14], -6)
    spot(hair, "lit_right", 3.8, 12, 190, 106, [9, 16, 17])
    spot(hair, "warm_adjacent", 4, 8, 78, 134, [34, 27, 19])
    mark(hair, "right_curl", 2.1, 25, 180, 154, 185, 179, 194, 195, 190, 207)
    mark(hair, "bounce_right", 1.4, 20, 169, 157, 172, 173, 178, 190)
    mark(hair, "soft_wave", 3.1, [-7, -9, -10], 164, 172, 172, 186, 176, 210, 184, 220)
    mark(hair, "kink", 1.4, 20, 158, 48, 165, 58, 177, 66, 180, 79)
    mark(hair, "inner_wave", 1.7, 14, 66, 159, 70, 172, 72, 192, 67, 211, 54, 217)
    mark(hair, "shine", 1.52, [12, 14, 17], 116, 68, 122, 64, 128, 64, 133, 68)
    mark(hair, "upper_temple", 1, 9, 150, 56, 156, 55, 164, 61)
    mark(hair, "right_high_band", 1.63, 9, 144, 64, 153, 65, 160, 68)
    mark(hair, "middle_part", 2, [38, 31, 25], 128, 80, 133, 74, 138, 73, 140, 66)
    mark(hair, "left_stray", 0.84, [22, 24, 23], 50, 190, 54, 199, 51, 210, 46, 215)
    # Vary the depth and direction of locks, avoiding equally spaced strands.
    rng = random.Random(48)
    for j in range(35):
        x = rng.uniform(97, 134)
        y = rng.uniform(49, 69)
        mark(
            hair,
            "whorl_" + str(j),
            rng.uniform(0.31, 1.15),
            rng.uniform(-11, 14),
            x,
            y,
            x - 10,
            y + rng.uniform(-1, 4),
            x - 23,
            y + 12,
            x - 30,
            y + 20,
        )
    # The warm/cool transitions are part of the head, not lines on top.
    s["tone"]["fringe"] = [-23, -20, -14]
    s["tone"]["root"] = [-23, -20, -16]
    s["tone"]["jaw_edge"] = [-31, -24, -22]
    s["tone"]["brow_light"] = [-2, 6, 6]
    s["tone"]["lower_left"] = [-9, -7, -9]
    s["tone"]["orbital_right"] = [-13, -14, -11]
    s["tone"]["orbital_left"] = [-12, -13, -15]
    s["tone"]["left_corner"] = [-19, -13, -15]
    s["tone"]["shadowed_corner"] = [-14, -5, -10]
    s["tone"]["lower_lip"] = [-3, -40, -27]
    s["tone"]["left_upper"] = [2, 5, 5]
    s["tone"]["eye_corner_bounce"] = [2, 11, 17]
    s["tone"]["bridge_light"] = [17, 18, 19]
    s["tone"]["left_inner"] = [-27, -29, -29]
    s["grain"] = [3.35, 0.86, 19, 1.26, 22]
    s["tone"]["tip_highlight"] = [8, 8, 7]
    s["tone"]["left_lash"] = [-35, -29, -29]
    s["tone"]["high_cheek"] = [15, 6, 18]
    spot(s, "upper_shadow", 4, 8, 160, 97, [-4, -10, -19], -37)
    spot(s, "forehead_warm", 18, 10, 110, 98, [2, -4, -12])
    spot(s, "right_forehead", 14, 10, 145, 95, [-4, -4, -4])
    spot(s, "bridge_shadow", 3, 8, 124, 144, [-15, -14, -12])
    spot(s, "lower_bridge", 4, 3.4, 132, 151, -10)
    spot(s, "side_of_tip", 2, 2, 122, 155, -11)
    spot(s, "soft_nostril", 2.5, 2, 137, 158, [1, 1, 1])
    spot(s, "nostril_right_tip", 1, 0.6, 135.6, 158.2, -11)
    spot(s, "right_corner_fold", 2.7, 2.7, 153, 167, [0, -4, -3])
    spot(s, "chin_pink", 6, 6, 134, 191, [7, 0, 8])
    spot(s, "right_mouth_light", 1.2, 1.2, 148, 169, 14)
    mark(s, "left_mouth_fold", 1.47, -10, 106, 166, 106, 171, 112, 178)
    mark(s, "nose_left_crease", 0.72, 10, 117.3, 152.5, 118.8, 155, 119.5, 157.6)
    mark(s, "mouth_rounding", 1.30, [-4, -13, -9], 121, 182, 130, 183, 137, 181)
    mark(s, "upper_lip_turn", 0.63, [-13, -4, 0], 117, 172, 122, 171.5, 125.6, 170.8, 128, 171.6)
    mark(s, "lower_shine", 0.7, [19, 4, 6], 125, 177.1, 129, 177.5, 133.2, 176.9)
    mark(s, "brow_left_full", 1.13, -20, 96.2, 117.1, 101, 118.2, 106, 119.5, 112, 120.8)
    mark(s, "brow_ridge_left", 1.75, [-9, -18, -16], 102, 119.8, 109, 121, 115.3, 122)
    mark(s, "brow_ridge_right", 1.1, [-18, -15, -18], 139.2, 121.4, 144.6, 120.1, 151, 119.3)
    mark(s, "brow_light_right", 1.1, [6, 5, 9], 145, 122.2, 154, 120.5, 161, 120.3)
    mark(s, "left_lid_light", 0.92, [15, 16, 20], 102, 123.5, 109, 124.1, 114, 126.1)
    mark(s, "inner_lid", 1.2, [10, 15, 18], 115, 131.5, 112, 132.7, 107, 133.8)
    mark(s, "left_lid_return", 0.7, -12, 112, 127, 115, 129, 117, 132)
    mark(s, "upper_glint", 0.59, 19, 150.4, 124, 154.5, 124, 157, 124.9)
    mark(s, "lip_line_middle", 0.5, -14, 126, 174.1, 131, 174.3, 136, 173.95)
    spot(s, "philtrum", 1.4, 2.5, 128, 166, [10, 6, 8])
    mark(s, "ear_shadow", 1.96, -23, 80, 126, 81, 140, 84, 156)
    mark(s, "right_ear_shadow", 1.45, [-27, -25, -24], 173, 125, 174, 140, 171.8, 154)
    mark(s, "collar_light", 1.6, 12, 146, 196, 154, 191, 162, 186)
    mark(s, "left_jaw", 1.6, -10, 84, 158, 89, 176, 99, 191)
    neck = p.surfaces["neck_throat"]
    mark(neck, "defined_jaw", 2.1, -28, 94, 185, 115, 201, 129, 204, 142, 201, 159, 188)
    spot(neck, "under_chin", 6, 7, 116, 211, -14)
    spot(neck, "warm_fill", 6, 8, 113, 196, -8)
    spot(neck, "nape", 6, 13, 94, 207, -16)
    spot(neck, "collar_gap", 17, 4, 85, 239, 20, -3)
    mark(
        neck, "rim", 1.47, [-29, -22, -15], 63, 234, 76, 249, 95, 261, 123, 266, 151, 262, 171, 253, 186, 234
    )
    mark(neck, "dark_fall", 2.5, -18, 133, 205, 138, 218, 138, 231)
    spot(neck, "neck_light", 5, 13, 135, 222, [18, 19, 20])
    spot(neck, "ear_cast_right", 13, 2.6, 176, 229, -17, 14)
    spot(neck, "ear_cast_left", 10, 2.6, 77, 231, -19, -15)
    blouse = p.surfaces["blouse_silk"]
    blouse["tone"]["base"] = [30, 88, 102]
    mark(blouse, "catch", 1.4, [10, 9, 10], 62, 234, 79, 253, 99, 264, 124, 266, 152, 262, 169, 254, 185, 232)
    spot(blouse, "edge", 27, 40, 8, 351, [-11, -20, -25])
    spot(blouse, "far_edge", 21, 49, 239, 337, [-9, -13, -20])
    spot(blouse, "lit_shoulder", 35, 24, 160, 253, [9, 11, 9])
    spot(blouse, "fold_light", 9, 19, 46, 268, [6, 9, 11])
    mark(blouse, "under_arm", 3, -13, 34, 318, 36, 341, 43, 358)
    mark(blouse, "arm", 2.6, -10, 11, 304, 28, 336, 34, 356)
    mark(blouse, "drape", 2.1, -11, 224, 309, 225, 326, 220, 342)
    mark(blouse, "neckline", 0.7, [-7, -9, -9], 63, 235, 77, 253, 105, 265, 129, 266.5, 163, 258, 184, 238)
    for name in ["left", "right"]:
        ear = p.surfaces[name + "_ear_pinna"]
        if name == "left":
            mark(ear, "inner_ridge", 1.1, -20, 70.1, 133, 72, 141, 78, 143, 79.2, 148)
            spot(ear, "canal", 3, 4, 79, 135, [-38, -31, -21])
            spot(ear, "ear_porosity", 1.5, 4, 72.7, 137, [24, 16, 17])
        else:
            mark(ear, "inner_ridge", 1.3, -21, 182, 136, 179, 140, 179, 145)
            spot(ear, "inner_helix", 1.8, 7, 184, 126, -19, 21)
            spot(ear, "concha_shadow", 3.3, 3.2, 178, 134, [-36, -48, -45])
            spot(ear, "canal", 2.41, 3, 179, 131, [-20, -24, -27])
            spot(ear, "light", 1.5, 3, 182, 146, 22)


def refine(p, s):
    # Preserve the bright window reflection while rounding off the whites,
    # adjust the near and far eye separately.
    for side in ["left", "right"]:
        sclera = p.surfaces["head_" + side + "_eye_sclera"]
        iris = p.surfaces["head_" + side + "_eye_iris"]
        if side == "left":
            spot(sclera, "inner_corner", 1.6, 1.1, 112.4, 131, -28)
            spot(iris, "light_side", 1, 2, 109.1, 129.7, 25)
            spot(iris, "cool_side", 1.3, 2, 102.3, 129, [4, 9, 12])
        else:
            spot(sclera, "inner_corner", 2.4, 1.2, 142.7, 131, [-41, -45, -40])
            spot(sclera, "outer_corner", 1.8, 1.5, 157.4, 129, [-16, -20, -18])
            spot(iris, "light_side", 1, 2, 146.6, 129, 19)
            spot(iris, "cool_side", 1.3, 2, 153.4, 130, [9, 9, 11])
    spot(s, "brow_plane", 6, 5, 130, 119, [-14, -19, -17])
    spot(s, "left_turn", 3, 3, 94, 126, 22)
    spot(s, "left_nose_bounce", 3, 5, 115, 134, [12, 20, 21])
    spot(s, "right_nose_bounce", 2.35, 6, 137.6, 136, [12, 14, 16])
    spot(s, "under_eye_fill", 7, 2, 150, 134.6, [-3, 7, 6])
    mark(s, "lower_lid_sheen", 0.61, 16, 145, 132.6, 149, 133.2, 154, 132.3)
    s["tone"]["lower_lid_right"] = [-10, -13, -11]
    s["tone"]["left_brow"] = [-72, -58, -52]
    s["tone"]["right_brow"] = [-76, -63, -59]
    s["tone"]["brow_left_full"] = [-13, -15, -13]
    mark(s, "brow_under_left", 1.1, [-15, -13, -9], 95.8, 118.4, 101.9, 119.3, 109.2, 121, 114.5, 122)
    mark(s, "brow_under_right", 1.2, [-23, -22, -19], 139.4, 122.4, 146.5, 120, 155.6, 117.9, 161.3, 117.1)
    spot(s, "brow_end", 1.8, 2.8, 161.8, 117, -18)
    mark(s, "squint", 0.97, 9, 87, 132, 92, 134, 97, 138)
    mark(s, "tear_catch", 0.8, 18, 110.7, 133.7, 112, 133.6, 114.7, 132.6)
    mark(s, "soft_lash", 1.1, -16, 157, 126, 158.7, 128.2, 160, 130)
    mark(s, "nasal_rim", 1.1, [-10, -9, -9], 122, 126, 122, 133.5, 123, 141)
    mark(s, "nasal_strip", 1.34, [-8, -11, -10], 130, 128, 130.5, 135, 131.8, 145)
    mark(s, "right_plane", 1.3, [6, 8, 5], 134.1, 132, 134.7, 138, 135.2, 143)
    spot(s, "nostril_half_tone", 2.4, 4, 116.7, 154, 14)
    spot(s, "tip_side_light", 2.1, 1.45, 136.7, 154.3, [-14, -16, -16])
    spot(s, "nasal_base", 1.3, 0.83, 136, 158.1, [-22, -17, -16])
    mark(s, "nose_return", 1.12, -10, 141, 152.7, 141.8, 154.5, 141.1, 156)
    mark(s, "nose_glint", 0.7, [12, 13, 12], 130, 151, 133, 152.1, 134.4, 152.4)
    spot(s, "eye_on_lit_side", 5, 6, 155, 143, [-7, -3, -5])
    spot(s, "lower_cheek", 16, 7, 151, 164, [-5, -7, -5])
    spot(s, "warm_cheek", 6, 5, 105, 165, [2, -11, -7])
    spot(s, "chin_fill", 16, 9, 132, 195, [3, -2, -7])
    spot(s, "chin_bounce", 6, 4, 131, 192, [6, 0, 4])
    spot(s, "mouth_light", 3.7, 2, 114.8, 173.5, [13, 20, 12])
    spot(s, "lip_relief_warm", 13, 3, 130, 176, [10, 1, 3])
    spot(s, "philtrum_turned", 6, 2.2, 126.7, 165.4, -8)
    spot(s, "far_lip", 3, 2, 116, 180, -9)
    s["tone"]["left_corner"] = [-24, -21, -15]
    s["tone"]["right_corner"] = [-31, -35, -31]
    s["tone"]["upper_lip"] = [-37, -57, -45]
    s["tone"]["lip_tint_right"] = [-19, 0, 16]
    mark(s, "chin_fold", 1.2, [-9, -6, -4], 119.1, 183, 126, 184.5, 133.7, 184.2)
    mark(s, "jaw_fill", 1.61, [17, 14, 15], 151, 194, 159, 189, 165, 182, 169, 173)
    mark(s, "corner_left", 0.75, [-15, -12, -7], 107.5, 170.4, 108.4, 171.5, 110, 172.8)
    mark(s, "right_smile", 0.83, [16, 10, 12], 153, 165, 154, 168, 153.3, 170)
    # Transition values on either side of a material boundary.
    mark(s, "brow_shadow", 1.6, [-30, -28, -26], 141, 80, 149, 83, 158.8, 89, 165.3, 100, 170, 115, 173, 131)
    mark(s, "warm_side", 1.21, [25, 20, 18], 85.5, 102, 96.6, 91, 108.4, 85, 122, 81)
    spot(s, "hair_shadow", 4, 10, 159, 95, [-8, -9, -14], -35)
    spot(s, "warm_forehead", 11, 7, 141, 98, [5, 3, 4])
    mark(s, "right_temple_edge", 0.85, [-30, -33, -32], 171.9, 117, 174, 134, 173, 150, 171, 160)
    hair = p.surfaces["waves_brunette"]
    mark(hair, "skin_light", 1.8, [75, 58, 48], 138, 79.5, 149, 83, 160, 90, 166.5, 102, 171, 116, 174, 131)
    mark(hair, "left_warmth", 0.95, [33, 27, 19], 79.5, 135, 80, 116, 84.2, 104, 88, 98, 103, 87)
    hair["tone"]["part_glint"] = [13, 16, 18]
    hair["tone"]["middle_part"] = [9, 10, 15]
    hair["tone"]["reflected_skin"] = [43, 32, 28]
    hair["tone"]["part"] = [40, 45, 49]
    hair["tone"]["forehead_bounce"] = [52, 47, 38]
    for key in hair["marks"]:
        if key.startswith("lock_"):
            hair["tone"][key] = [round(0.61 * v, 2) for v in hair["tone"][key]]
    spot(hair, "wisps", 4, 14, 51, 207, [32, 40, 39])
    spot(hair, "upper_fill", 11, 12, 142, 51, [7, 10, 10])
    spot(hair, "upper_warmth", 8, 8, 156, 53, [12, 9, 7])
    spot(hair, "left_ear_lights", 8, 17, 60, 119, 8)
    spot(hair, "lock_under_chin", 6, 21, 164, 202, [17, 12, 8])
    spot(hair, "low_mid", 12, 20, 189, 194, -13)
    mark(hair, "teal_reflection", 1.4, [22, 41, 38], 146, 41, 159, 45, 171, 58, 182, 73, 191, 100)
    mark(hair, "fine_ends", 1.37, [21, 33, 31], 160, 219, 165, 227, 178, 229, 191, 226, 201, 225)
    for k, g in [("left", [23, 22, 15]), ("right", [29, 16, 17])]:
        ear = p.surfaces[k + "_ear_pinna"]
        ear["tone"]["concha"] = [-v for v in g]
        ear["tone"]["helix"] = [11, 13, 14]
    spot(p.surfaces["right_ear_pinna"], "near_face", 2.3, 5, 175.6, 138, [35, 37, 34])
    spot(p.surfaces["left_ear_pinna"], "near_face", 2.8, 5, 78, 138, [8, 13, 10])
    neck = p.surfaces["neck_throat"]
    neck["tone"]["defined_jaw"] = [-12, -11, -9]
    mark(
        neck,
        "jaw_half_tone",
        1.62,
        [48, 37, 30],
        91,
        183,
        106,
        197,
        119,
        203,
        131,
        204,
        143,
        200,
        154,
        193,
        161,
        188,
    )
    spot(neck, "nose_shadow", 4, 6, 123, 211, -9)
    spot(neck, "side_turn", 3, 9, 105, 211, 13)
    spot(neck, "reflection", 8, 6, 92, 233, [5, 10, 12])
    spot(neck, "collarbone_mid", 5, 5, 136, 250, -10)
    blouse = p.surfaces["blouse_silk"]
    spot(blouse, "side_diffuse", 17, 43, 11, 306, [6, 9, 10])
    spot(blouse, "bright_seam", 8, 14, 224, 282, 10)
    spot(blouse, "near_collar", 12, 9, 133, 269, -10)
    spot(blouse, "collar_bounce", 6, 9, 164, 258, 9)
    spot(blouse, "left_drape", 7, 11, 54, 333, -9)
    spot(blouse, "right_drape", 4, 23, 235, 301, -6, 23)
    mark(blouse, "shoulder_light", 2.34, 12, 18, 250, 35, 247, 61, 236)
    mark(blouse, "right_shoulder_light", 1.84, 12, 192, 236, 215, 245, 234, 250, 248, 262)
    mark(blouse, "weave", 1.33, 11, 64, 236, 74, 250, 94, 261, 114, 265.7, 135, 265.8, 158, 261, 179, 244)
    blouse["grain"] = [2.55, 1.16, 87, 2.45, 841]
    back = p.surfaces["backdrop_paper"]
    back["tone"]["contact"] = [-18, -26, -26]
    spot(back, "upper_left", 44, 39, 12, 26, -3)
    spot(back, "above", 41, 30, 136, 17, 4)
    # Natural variation at the temple, crown and ends. All the curves live
    # in the local coordinates of a material, including the flyaways.
    s["tone"]["brow_shadow"] = [-17, -18, -16]
    s["tone"]["root"] = [-12, -8, -8]
    s["tone"]["right_temple_edge"] = [-11, -16, -15]
    s["tone"]["brow_under_left"] = [-21, -19, -16]
    s["tone"]["left_arch"] = [-20, -22, -22]
    s["tone"]["left_brow"] = [-65, -52, -46]
    s["tone"]["right_brow"] = [-68, -59, -54]
    s["tone"]["left_contour"] = [-12, -15, -13]
    s["tone"]["right_contour"] = [-9, -15, -17]
    s["tone"]["brow_under_right"] = [-27, -25, -22]
    spot(s, "outer_orbit", 2.7, 4, 158, 129, -12)
    spot(s, "outer_fold_left", 2.1, 2.4, 96, 130, -10)
    spot(s, "tear_duct_right", 2, 1.6, 140.9, 131.3, -19)
    spot(s, "rosy_cheek", 8, 10, 106, 156, [5, -2, 1])
    spot(s, "nose_warmth", 8, 5, 129, 158, [6, 1, -2])
    mark(s, "near_alar_side", 0.96, [-12, -10, -7], 144, 155, 148, 159, 151, 162)
    mark(s, "philtrum_shine", 1.26, [5, 12, 12], 129, 162, 130, 166, 130, 169)
    mark(s, "lip_midtone", 1.4, [-11, 3, -3], 129, 179, 134, 178, 140, 176, 145, 174.8)
    mark(s, "cheek_bounce", 2.7, [7, -2, -3], 149, 175, 152, 178, 160, 180)
    mark(s, "right_chin", 1.7, [-11, -8, -7], 104, 194, 119, 202.4, 129, 204, 142, 200)
    s["grain"] = [3.15, 1.05, 14, 1.1, 22]
    neck["tone"]["jaw_half_tone"] = [30, 22, 17]
    neck["tone"]["defined_jaw"] = [-19, -16, -13]
    mark(neck, "neck_edge", 0.93, -22, 93, 200, 92, 216, 88, 224)
    mark(neck, "neck_return", 0.92, -26, 159, 192, 159.5, 212, 163, 222)
    hair["tone"]["skin_light"] = [55, 44, 38]
    hair["grain"] = [3.32, 0.84, 63, 2.42, 741]
    spot(hair, "catch_right", 3.6, 16, 195, 189, [10, 17, 16], -17)
    spot(hair, "nape_right", 3, 12, 194, 207, [17, 20, 22], 23)
    spot(hair, "left_nape", 6, 19, 51, 187, [8, 11, 11])
    spot(hair, "temple_lit", 2.6, 13, 77, 118, 14, 12)
    spot(hair, "ear_right", 2, 9, 185, 120, [44, 36, 28], 11)
    spot(hair, "ear_left", 2.1, 7, 66, 129, [17, 10, 8], -7)
    mark(
        hair,
        "wash_crown",
        1.5,
        [23, 26, 26],
        61,
        95,
        73,
        67,
        82,
        56,
        98,
        47,
        121,
        37,
        130,
        37,
        144,
        41,
        157,
        44,
        166,
        51,
    )
    mark(hair, "lower_bound", 1.6, [23, 31, 26], 41, 216, 49, 225, 58, 228, 72, 231, 84, 228, 90, 224)
    mark(hair, "near_ear", 1.4, [29, 23, 18], 187, 123, 182, 149, 176, 156, 170, 158, 168, 179)
    mark(hair, "left_jaw", 1.42, [30, 22, 16], 81, 154, 85, 170, 92, 184, 96, 189)
    mark(hair, "irregular_lock", 1.65, -11, 54, 168, 57, 182, 53, 194, 55, 208)
    mark(hair, "curve_left", 0.81, 19, 57, 184, 60, 198, 58, 207, 52, 214)
    mark(hair, "shine_right", 1.18, 17, 178, 153, 182, 164, 188, 176, 191, 189)
    mark(hair, "kink_right", 1.26, 15, 189, 167, 194, 177, 197, 192, 196, 201)
    mark(hair, "turn_right", 0.86, -16, 187, 157, 189, 168, 195, 187, 195, 199, 191, 209)
    for j, path in enumerate(
        [
            [96, 90, 105, 86, 119, 82, 133, 80],
            [143, 81, 149, 84, 158, 90, 167, 103],
            [87, 100, 92, 97, 101, 91, 117, 83],
            [164, 96, 169, 108, 171, 119, 174, 126],
        ]
    ):
        mark(s, "fine_roots_" + str(j), 1.53, [-15, -14, -13], *path)
    blouse["tone"]["fold_4"] = [-8, -9, -10]
    blouse["tone"]["fold_17"] = [-7, -8, -8]
    blouse["tone"]["fold_10"] = [-5, -5, -5]
    spot(blouse, "left_sleeve_light", 4, 14, 27, 286, [10, 14, 16], -12)
    spot(blouse, "armhole_light", 7, 9, 42, 329, 8, -4)
    mark(blouse, "underarm_ridge", 1.26, -9, 37, 343, 48, 335, 59, 333, 68, 335)
    mark(blouse, "far_seam", 1.2, 8, 219, 316, 223, 309, 228, 300, 233, 288)
    mark(blouse, "far_crease", 0.92, -22, 220, 343, 226, 333, 230, 330)
    spot(blouse, "drape_shadow", 5, 17, 221, 344, -8)
    spot(blouse, "lower_left_sleeve", 4, 17, 12, 340, 8, -17)
