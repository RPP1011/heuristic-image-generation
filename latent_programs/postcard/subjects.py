"""Procedural constructions in local coordinates. No captured object outlines."""

from .draw import Part, mix
from .plan import COLORS, stream


def shore(p, plan, c):
    g = plan["geometry"]
    x, foot = g["landmark_base"]
    a = Part(p, "headland", (x, foot), mirror=x < 128)
    tip = -abs(x - g["shore_tip"])
    sea = g["horizon"] - foot
    night = plan["resolved"]["time"] == "night"
    rng = stream(plan["seed"], "strata")
    rock = c["rock"]
    shadow = mix(rock, "020f20", 0.35)
    face = mix(rock, c["shade"], 0.32 if night else 0.6)
    gold = mix(c["cloud"], c["shade"], 0.19)
    green = "164147" if night else "8d963b"
    # A receding rock shelf. Its upper edge contains a flat pad at the tower base.
    edge = [
        (tip, sea + 3),
        (tip + 7, sea - 1),
        (tip * 0.63, 2),
        (tip * 0.43, 0),
        (-16, -1),
        (8, -1),
        (29, -3),
        (44, -7),
        (95, -10),
    ]
    bottom = [
        (95, sea + 73),
        (52, sea + 64),
        (40, sea + 51),
        (9, sea + 45),
        (2, sea + 40),
        (-15, sea + 37),
        (-21, sea + 26),
        (tip * 0.79, sea + 22),
        (tip * 0.86, sea + 12),
        (tip - 7, sea + 11),
    ]
    a.shape(
        [(u, v + (rng.uniform(1, 4) if v >= sea + 8 else 0)) for u, v in edge + bottom],
        c["foam"],
        to=mix(c["foam"], c["water"], 0.54),
        grain=4,
    )
    a.shape(edge + bottom, face, to=shadow, grain=6, name="basalt")
    for i in range(1, len(bottom) - 1):
        u, v = bottom[i]
        right = bottom[i - 1][0]
        y = rng.uniform(2, 10)
        top = u + rng.uniform(1, 8)
        a.shape(
            [
                (u, v),
                (u + 2, v - 6),
                (top, y + 4),
                (top + 4, y),
                (right + 5, y + 2),
                (right + 3, y + 7),
                (right, bottom[i - 1][1]),
            ],
            mix(rock, face, rng.uniform(0.14, 1)),
            to=mix(rock, shadow, 0.64),
            grain=4,
        )
        a.shape(
            [(u, v), (top - 2, y + 7), (top + 4, y), (top + 1, y + 15), (u + 2, v - 3)],
            face,
            to=rock,
            grain=3,
        )
        a.shape(
            [(u, v), (u - 6, v + 1), (u + 8, v + 1.8), (u + 18, v + 0.75)],
            mix(c["water"], c["foam"], 0.71),
        )
    a.shape(
        edge
        + [(95, 7), (74, 13), (33, 4), (6, 8), (-6, 4), (-17, 6), (tip * 0.8, sea + 7)],
        green,
        to=rock,
        grain=4,
    )
    a.shape(
        edge
        + [(95, -1), (43, -4), (34, 1), (19, 2), (7, 3), (-12, 0.8), (tip * 0.72, 3)],
        gold,
        to=mix(green, gold, 0.48),
        grain=5,
    )
    for i in range(14):
        u = rng.uniform(-24, 78)
        v = rng.uniform(0, 5) - max(0, u) * 0.08
        a.shape(
            [(u, v), (u + 9, v - 1), (u + 4, v + 0.7)], rng.choice([green, face, gold])
        )
    for i in range(9):
        u = rng.uniform(tip - 17, 18)
        v = sea + 14 + (u - tip) * 0.62 + rng.uniform(0, 11)
        w = rng.uniform(2, 8)
        a.shape(
            [
                (u - w, v),
                (u - w * 0.2, v - w * 0.55),
                (u + 0.5 * w, v - w * 0.37),
                (u + w, v),
            ],
            rock,
            to=shadow,
        )
        a.shape(
            [(u - w * 1.7, v), (u + w * 1.45, v), (u + w * 0.49, v + 1.24)],
            mix(c["foam"], c["water"], 0.5),
        )
    # Tapered windbreak behind the landmark.
    for j, u in enumerate((22, 28, 33, 46, 52, 57, 69, 82)):
        height = rng.uniform(8, 23)
        b = -0.087 * u
        if plan["resolved"]["landmark"] == "cottage":
            height *= 1.63
        a.shape(
            [
                (u - 3.6, b),
                (u - 2.8, b - height * 0.7),
                (u - 1, b - height),
                (u + 1, b - height * 0.8),
                (u + 4, b),
            ],
            mix(rock, "073941", 0.31),
            to=shadow,
            smooth=True,
            grain=3,
        )


def house(p, origin, scale, mirror, c, paint, night, parent):
    a = Part(p, "cottage", origin, scale, mirror, parent)
    ink = c["rock"]
    light = "9cb6be" if night else "fff0c6"
    wall = "325069" if night else "e5975c"
    glow = "ffd581" if night else ink
    a.shape(
        [(-19, 0), (-19, -13), (-10, -22), (0, -13), (0, 0)],
        light,
        to=mix(light, wall, 0.27),
        grain=3,
        name="gable",
    )
    a.rect(0, -14, 20, 0, wall, to=mix(wall, ink, 0.2), grain=3, name="wall")
    a.shape(
        [(-10, -22), (11, -22), (22, -13), (-0.2, -13)],
        paint,
        to=mix(paint, ink, 0.51),
        grain=3,
        name="roof",
    )
    a.rect(9, -26, 12, -19, wall)
    a.rect(8.5, -26, 12.6, -24.5, ink)
    a.stroke(-21, -12, -10, -22.6, 1.25, ink)
    a.stroke(-10, -22.5, 0.4, -12.7, 1.3, ink)
    a.rect(-0.3, -13, 22, -11.9, ink)
    # Under-eave shadows, door jambs and sash bars share the house transform.
    a.shape(
        [(-19, -12.7), (-10, -22), (0, -13), (0, -11.4), (-10, -20), (-19, -11)],
        mix(wall, ink, 0.34),
    )
    a.rect(-18.8, -1.3, 20, 0.05, mix(wall, ink, 0.48))
    if night:
        a.shape(
            [
                (9, -26),
                (10, -30),
                (6, -33),
                (1, -33.5),
                (-8, -35),
                (-13, -38),
                (-4, -36),
                (6, -35.5),
                (11, -33),
                (12, -30),
            ],
            "527184",
            smooth=True,
        )
    a.rect(-12.4, -8.2, -7.7, 0, ink)
    a.rect(-11.6, -7.6, -8.5, 0, mix(ink, paint, 0.52))
    a.oval(-10, -13, 1.35, 1.35, glow)
    for u in (-16.5, -4.3, 4, 10, 16):
        a.rect(u - 1.8, -8.8, u + 1.8, -3.4, ink)
        for j in (0, 1):
            a.rect(u - 1.4 + 1.5 * j, -8.4, u - 0.15 + 1.5 * j, -4.1, glow)
        a.stroke(u - 2, -3.6, u + 2, -3.6, 0.45, light)
        a.stroke(u - 1.6, -6.7, u + 1.6, -6.7, 0.33, ink)


def landmark(p, plan, c):
    origin = plan["geometry"]["landmark_base"]
    x, _ = origin
    scale = plan["geometry"]["landmark_scale"]
    kind = plan["resolved"]
    night = kind["time"] == "night"
    paint = COLORS[kind["landmark_color"]]
    ink = c["rock"]
    if kind["landmark"] == "cottage":
        house(p, origin, scale, x < 128, c, paint, night, "headland")
        return
    a = Part(p, "lighthouse", origin, scale, x < 128, "headland")
    house(p, a.pt(22, -0.7), scale * 0.82, x < 128, c, "ae432e", night, "headland")
    cream = "abd2d4" if night else "fff3d5"
    shade = "21425c" if night else "ad8174"
    for i in range(5):
        b = -13 * i
        t = b - 13
        r = 13 - i * 1.26
        w = r - 1.26
        base, far = (cream, shade) if i % 2 == 0 else (paint, mix(paint, ink, 0.58))
        a.shape(
            [
                (-r, b),
                (0, b + 0.56),
                (r, b - 0.2),
                (w, t - 0.4),
                (0, t + 0.47),
                (-w, t),
            ],
            base,
            to=far,
            side=True,
            grain=3,
            name=f"band_{i + 1}",
        )
        a.shape(
            [(-r, b), (-0.52 * r, b + 0.31), (-0.52 * w, t + 0.15), (-w, t)],
            mix(base, c["sun"], 0.11),
            to=base,
            side=True,
        )
        a.shape(
            [(0.58 * r, b + 0.15), (r, b - 0.2), (w, t - 0.4), (0.58 * w, t + 0.1)],
            mix(far, ink, 0.13),
            to=far,
            side=True,
        )
    a.rect(-14, -1.5, 14, 1.5, ink)
    for u in (-26, -21, -16):
        a.stroke(u, -3, u, 1, 0.6, ink)
    a.stroke(-26, -2.5, -16, -2.5, 0.38, ink)
    a.stroke(-26, -1, -16, -1, 0.38, ink)
    a.rect(-5, -10, 1, 0, ink)
    a.rect(-4.1, -9.4, 0.1, -1, mix(ink, "a54e35", 0.33))
    a.oval(-2, -9.5, 3, 2, ink)
    for j in range(4):
        yy = -20 - 12.5 * j
        a.rect(-2.9, yy - 2.3, -0.2, yy + 2, ink)
        a.rect(-2.35, yy - 1.85, -0.7, yy + 0.5, c["sun"] if night else "49757d")
        a.rect(-3.6, yy + 1.9, 0.45, yy + 2.5, ink)
    deck = Part(p, "lantern", a.pt(0, -65), scale, x < 128, "lighthouse")
    deck.shape(
        [(-11, -2), (11, -2), (11, 0), (7, 4), (-7, 4), (-11, 0)],
        ink,
        to=mix(ink, shade, 0.39),
    )
    deck.rect(-11.5, -2.8, 11.5, -1.6, ink)
    for u in (-10.4, -7, -3, 0, 3, 7, 10.4):
        deck.stroke(u, -7, u, -2.2, 0.51, ink)
    deck.stroke(-10.8, -7, 10.8, -7, 0.62, ink)
    deck.rect(-6.5, -16, 6.5, -2, ink)
    deck.rect(-5.4, -14.4, 5.4, -6.2, "ffbd45", to="fff7b2", name="glass")
    deck.oval(-1, -10.1, 2.7, 3.4, "fffed8")
    for u in (-3.4, 2.3):
        deck.rect(u, -15, u + 0.69, -5.4, ink)
    deck.shape([(-8.5, -15), (-5.8, -18), (0, -22.5), (6, -18), (8.5, -15)], ink)
    deck.shape([(-8, -15.3), (0, -22.5), (-2, -16)], "d0583c")
    deck.rect(-8.5, -16, 8.5, -14.6, ink)
    deck.oval(0, -22, 1.2, 1.25, ink)
    deck.stroke(0, -22, 0, -26, 0.63, ink)


def sails(p, plan, c):
    spec = plan["resolved"]
    dark = spec["time"] == "night"
    ink = c["rock"]
    sail = COLORS[spec["boats_color"]]
    for i, (x, y, scale) in enumerate(plan["geometry"]["boats"], 1):
        a = Part(p, f"boat_{i}", (x, y), scale, spec["boats_side"] == "right")
        a.oval(0, 1, 30, 1.25, mix(ink, c["water"], 0.5))
        a.shape([(-20, -3), (20, -5), (15, 0), (9, 1), (-14, 1)], ink, name="hull")
        a.stroke(-18, -2.45, 18, -3.9, 0.8, "d04f2c")
        a.stroke(-3, -4, -3, -51, 0.71, ink)
        a.stroke(-3, -49, 17, -5, 0.33, ink)
        a.stroke(-3, -47, -17, -4, 0.29, ink)
        a.shape([(-3, -51), (-3, -47), (-12, -50)], "f04d25", name="flag")
        a.shape(
            [(-4, -46), (-5, -25), (-7, -17), (-17, -9), (-4, -8)],
            sail,
            to=mix(sail, c["cloud"], 0.43),
            grain=3,
            name="jib",
        )
        a.shape(
            [(-2, -48), (-2, -9), (18, -11), (10, -20)],
            sail,
            to=mix(sail, c["cloud"], 0.48),
            grain=3,
            name="main",
        )
        a.shape(
            [(10, -20), (18, -11), (-2, -9), (-2, -10.3)], mix(sail, c["shade"], 0.39)
        )
        a.shape([(-2, -46), (-2, -9), (1, -9)], mix(sail, c["shade"], 0.42))
        a.shape([(-10, -4), (-7, -7), (2, -7), (7, -4)], ink)
        a.rect(-6, -6.7, 2, -5.5, c["sun"] if dark else sail)
        a.stroke(-3, -8, 18, -10.1, 0.67, ink)
        a.stroke(-2, -24, 7, -26, 0.22, mix(sail, c["shade"], 0.43))
        a.stroke(-2, -16, 12, -18, 0.22, mix(sail, c["shade"], 0.43))
        for j in range(5):
            u, v = (j % 2) * 5 - 4, 3.4 + j * 2.65
            w = 16 - j * 2
            a.shape(
                [
                    (u - w, v),
                    (u + w, v - 0.3),
                    (u + w * 0.2, v + 0.88),
                    (u - w * 0.72, v + 0.59),
                ],
                mix(sail, c["deep"], 0.64 + j * 0.065),
            )
        a.shape([(-40, 2), (-17, 0), (-10, 0.5)], c["foam"])


def birds(p, plan):
    spec = plan["resolved"]
    x, y = plan["geometry"]["flock"]
    rng = stream(plan["seed"], "birds")
    for j, (dx, dy, z) in enumerate(
        [(0, 2, 1), (-16, 9, 0.63), (18, -5, 0.77), (13, 14, 0.47), (-30, 2, 0.52)][
            : spec["gulls"]
        ]
    ):
        a = Part(p, f"gull_{j + 1}", (x + dx, y + dy), z)
        p["groups"][a.name]["turn_deg"] = round(rng.uniform(-20, 20), 1)
        a.shape(
            [
                (-9, -3),
                (-6, -3),
                (-1, -1),
                (0, 0),
                (2, -2),
                (6, -3),
                (9, -2.4),
                (5, -2),
                (2.5, -0.8),
                (0, 2),
                (-4, -1.1),
            ],
            COLORS[spec["gulls_color"]],
        )


def foreground(p, plan, c):
    """A small near bank, on the open side of the bay."""
    night = plan["resolved"]["time"] == "night"
    a = Part(
        p,
        "near_bank",
        (0 if plan["resolved"]["landmark_side"] == "right" else 256, 248),
        mirror=plan["resolved"]["landmark_side"] == "left",
    )
    rng = stream(plan["seed"], "grasses")
    ink = mix(c["rock"], "051f2a", 0.68)
    green = mix(ink, c["water"], 0.34)
    a.shape(
        [
            (0, -23),
            (10, -17),
            (25, -11),
            (42, -10),
            (50, -5),
            (65, -4),
            (77, 3),
            (0, 7),
        ],
        green,
        to=ink,
        grain=3,
    )
    a.shape([(0, -17), (25, -8), (37, -7), (57, 1), (40, 6), (0, 5)], ink, grain=2)
    for i in range(37):
        u = rng.uniform(7, 64)
        v = -14 + 0.25 * u
        height = rng.uniform(5, 18) * (1.25 - u / 78)
        dx = rng.uniform(-5, 8)
        a.shape(
            [
                (u - 1, v + 3),
                (u - 0.7, v - height * 0.26),
                (u + dx, v - height),
                (u + 0.41 * dx + 1, v - height * 0.43),
                (u + 1.1, v + 2),
            ],
            rng.choice([ink, green, ink]),
        )
    for i, (x, y) in enumerate(
        [(12, -32), (18, -22), (24, -27), (37, -19), (45, -13), (31, -13), (53, -9)]
    ):
        a.stroke(x - 4, y + 14, x, y, 0.48, ink)
        col = (
            "88b9bc" if night else rng.choice(["f58c3f", "e25536", "e14a31", "f5b546"])
        )
        a.shape(
            [
                (x - 2.8, y - 1),
                (x - 1.8, y - 2.3),
                (x - 0.5, y - 1.8),
                (x + 1, y - 2.9),
                (x + 3, y - 1.7),
                (x + 2, y + 0.1),
                (x, y + 1),
                (x - 1.8, y + 0.5),
            ],
            col,
            smooth=True,
        )
        a.shape([(x - 1.7, y), (x + 0.7, y + 0.4), (x, y + 1.5)], ink)
