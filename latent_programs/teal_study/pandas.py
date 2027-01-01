"""One supplied head, two requested occurrences. No new classifier weights."""

from pathlib import Path

import cv2
import numpy as np

from confluence.code import decode
from dream_manual.faces import frame
from dream_manual.grids import expand, quantize
from dream_manual.studio import check_move, save, store
from dream_sample.paint import Paint
from semantic_fit.sources import load_skill
from tabby.program import apply, compile_scene, edited, signal, transform, visibility

from .portrait import mark, spot
from .study import grid, image, measure, read, sheet

FIRST = (190, 210, 1.0, 1)


def start():
    p = Paint()
    p.groups["world"].update(pivot=[0, 0], scale=256 / 545)
    p.group("wood")
    p.box(-15, -15, 565, 565, "423c25", dx=10, dy=0, grain=[6, 2, 80, 2], name="shade")
    return p


def head(p, name, pose, parent="world"):
    u, v, scale, sign = pose
    frame(p, name, parent, u, v, scale)

    def surface(key, pts, c):
        return p.soft(
            [(x * sign, y) for x, y in pts],
            c,
            dx=0,
            dy=0,
            rounding=(0, 0, 0),
            grain=[9, 0.85, 68, 2.1],
            name=key,
        )

    def ridge(s, key, w, *path):
        mark(s, key, w, 0, *[v if j % 2 else v * sign for j, v in enumerate(path)])

    for side, outer, inner in [
        (
            "near",
            [(-44, -11), (-48, -33), (-46, -48), (-41, -52), (-27, -48), (-18, -39), (-14, -22)],
            [(-37, -17), (-41, -34), (-38, -45), (-31, -44), (-20, -34), (-19, -23)],
        ),
        (
            "far",
            [(28, -26), (35, -44), (42, -50), (48, -50), (50, -40), (48, -24), (46, -12)],
            [(33, -28), (41, -42), (46, -44), (46, -35), (43, -25)],
        ),
    ]:
        surface(side + "_ear", outer, "e7d4ba")
        surface(side + "_inner", inner, "261c16")
    f = surface(
        "coat",
        [
            (-49, 10),
            (-43, -7),
            (-36, -20),
            (-24, -37),
            (-10, -44),
            (8, -45),
            (27, -40),
            (39, -28),
            (44, -12),
            (49, 8),
            (49, 24),
            (39, 36),
            (22, 46),
            (3, 47),
            (-19, 43),
            (-41, 30),
        ],
        "9c502b",
    )
    for key, x, y, w, h in [
        ("crown", 4, -30, 22, 14),
        ("left", -24, 3, 14, 19),
        ("right", 36, -5, 7, 19),
        ("chin", 14, 37, 26, 12),
        ("brow", 16, 0, 9, 20),
        ("muzzle", 10, 18, 22, 10),
    ]:
        spot(f, key, w, h, x * sign, y, 0)
    ridge(f, "tuft", 3, -46, -6, -36, -17, -26, -20)
    ridge(f, "ridge", 4, 18, -13, 15, 5, 16, 18)
    for side, x, t in [("near", 4, -1), ("far", 32, 1)]:
        ridge(f, side + "_socket", 4, x + 4 * t, 7, x, 11, x - 4 * t, 14)
        ridge(f, side + "_brow", 2.5, x + 2 * t, -5, x, 2, x - t * 1.2, 7)
        ridge(f, side + "_bridge", 3, x + 2 * t, 14, x + 2 * t, 17, x + 6 * t, 26)
        surface(
            side + "_eye",
            [(x - 4, 8), (x - 1, 9), (x + 3, 9), (x + 4, 11), (x + 1, 13), (x - 2, 12)],
            "161516",
        )
    surface("cheek", [(-24, 14), (-20, 6), (-13, 2), (-8, 7), (-12, 15), (-14, 22), (-22, 31)], "eddcd6")
    surface("other_cheek", [(37, 7), (42, 5), (46, 13), (47, 23), (43, 24), (39, 17)], "e6d5c7")
    muzzle = surface(
        "muzzle",
        [
            (-6, 28),
            (1, 20),
            (10, 17),
            (16, 12),
            (22, 14),
            (33, 22),
            (37, 31),
            (31, 40),
            (19, 46),
            (5, 44),
            (-4, 38),
        ],
        "f1e9d9",
    )
    ridge(muzzle, "mouth", 1.5, 11, 38, 20, 36, 26, 38, 31, 36)
    ridge(muzzle, "divide", 1, 20, 31, 20, 36)
    spot(muzzle, "under", 10, 4, 18 * sign, 40, 0)
    surface("nose", [(12, 26), (17, 23), (25, 23), (29, 27), (25, 32), (21, 34), (15, 31)], "201916")


def search(p):
    # Get a masked descriptor of the *fitted structural program*. Exclude the
    # annotated occurrence. There are no supplied second-head coordinates.
    ids = visibility(p, size=545)
    mask = (ids > 1).reshape(545, 2, 545, 2).mean((1, 3)) > 0.5
    yy, xx = np.where(mask)
    left, t, r, b = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
    target = signal(p, size=545)[t:b, left:r]
    return target, mask[t:b, left:r].astype("uint8"), (int(left), int(t))


def locate(a, p, exclude_seed=True):
    target, mask, (left, t) = search(p)
    src = cv2.GaussianBlur(a.astype("f"), (5, 5), 1.1)
    best = []
    for sign in (1, -1):
        for step in range(15, 28):
            scale = step / 20
            m = cv2.resize(mask[:, ::sign], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            sim = cv2.matchTemplate(
                src, cv2.resize(target[:, ::sign], None, fx=scale, fy=scale), cv2.TM_CCOEFF_NORMED, mask=m
            )
            yy, xx = np.indices(sim.shape)
            x = xx + round(scale * (FIRST[0] - left if sign == 1 else mask.shape[1] - (FIRST[0] - left)))
            y = yy + round(scale * (FIRST[1] - t))
            if exclude_seed:
                sim[(x - FIRST[0]) ** 2 + (y - FIRST[1]) ** 2 < mask.shape[1] ** 2] = -np.inf
            j, i = np.unravel_index(np.nanargmax(sim), sim.shape)
            best.append((float(sim[j, i]), int(x[j, i]), int(y[j, i]), scale, sign))
    return sorted(best, reverse=True)


def wood(p):
    # Scene-specific guide, kept out of the search.
    s = p.surfaces["wood_shade"]
    for name, x, y, w, h in [
        ("sun", 236, 15, 103, 99),
        ("open", 302, 110, 95, 58),
        ("floor", 307, 516, 92, 60),
        ("upper", 493, 141, 62, 71),
        ("dapple", 232, 169, 66, 40),
    ]:
        spot(s, name, w, h, x, y, 0)
    for i, (x, dx, width) in enumerate(
        [
            (17, -18, 25),
            (75, 12, 35),
            (120, -5, 12),
            (160, -32, 15),
            (198, -27, 24),
            (232, -66, 15),
            (275, 16, 8),
            (312, -59, 12),
            (362, 35, 12),
            (411, 21, 35),
            (455, 26, 28),
            (501, 10, 24),
        ]
    ):
        mark(s, f"trunk_{i}", width, 0, x, -10, x + 0.1 * dx, 102, x + 0.7 * dx, 233, x + dx, 530)
        mark(
            s,
            f"light_{i}",
            0.26 * width,
            0,
            x + width,
            -10,
            x + width + 0.1 * dx,
            102,
            x + width + 0.7 * dx,
            233,
            x + width + dx,
            530,
        )
    for i in range(56):
        x = p.r.uniform(6, 540)
        y = p.r.uniform(-1, 184) if i < 44 else p.r.uniform(418, 544)
        r = p.r.uniform(6, 17)
        spot(s, f"bokeh_{i}", r, r, x, y, 0)
    # Bright openings and trunks in the background. Use spots for a
    # defocused background, with a single continuous material.
    for j in range(92):
        x = p.r.uniform(0, 539)
        y = p.r.uniform(0, 156) if j < 70 else p.r.uniform(415, 542)
        w = p.r.uniform(4, 11)
        spot(s, f"sunspot_{j}", w, w * 0.9, x, y, 0)
    p.group("perch")
    bark = p.soft(
        [
            (-55, 90),
            (6, 164),
            (58, 219),
            (119, 273),
            (202, 302),
            (305, 328),
            (463, 368),
            (574, 377),
            (576, 516),
            (432, 498),
            (301, 481),
            (161, 451),
            (59, 402),
            (-26, 348),
        ],
        "614436",
        dx=0,
        dy=0,
        rounding=(0, 0, 0),
        grain=[12, 1.26, 25, 2.8],
        name="bark",
    )
    for j in range(16):
        dy = j * 9
        mark(
            bark,
            f"grain_{j}",
            p.r.uniform(2, 6),
            0,
            -23,
            177 + dy,
            102,
            288 + dy,
            239,
            344 + dy,
            409,
            380 + dy,
            563,
            392 + dy,
        )
    for j in range(18):
        x = p.r.uniform(6, 525)
        y = 203 + 0.84 * x - 0.0009 * x * x + p.r.uniform(-4, 120)
        spot(bark, f"moss_{j}", p.r.uniform(13, 35), p.r.uniform(4, 13), x, y, 0, 31 - x * 0.05)


def body(p, name, pose):
    x, y, scale, sign = pose
    frame(p, name, "world", x, y, scale)

    def section(key, points, c):
        return p.soft(
            [(sign * u, v) for u, v in points],
            c,
            dx=0,
            dy=0,
            rounding=(0, 0, 0),
            grain=[7, 1, 35 * sign, 2.6],
            name=key,
        )

    torso = section(
        "rust",
        [
            (-32, -23),
            (-69, -9),
            (-104, 12),
            (-125, 45),
            (-136, 87),
            (-126, 120),
            (-68, 137),
            (-27, 116),
            (-12, 75),
            (13, 42),
        ],
        "864328",
    )
    spot(torso, "shoulder", 32, 18, -75 * sign, 14, 0, -23 * sign)
    spot(torso, "haunch", 19, 43, -113 * sign, 67, 0)
    for i in range(6):
        d = i * 8
        mark(
            torso,
            "ruff_" + str(i),
            3,
            0,
            (-47 - d) * sign,
            1,
            (-68 - d) * sign,
            22,
            (-77 - d) * sign,
            47,
            (-84 - d) * sign,
            94,
        )
    section(
        "bib",
        [
            (-49, 8),
            (-14, 11),
            (33, 20),
            (53, 56),
            (62, 97),
            (46, 116),
            (12, 118),
            (-40, 127),
            (-81, 121),
            (-102, 79),
            (-76, 57),
        ],
        "201818",
    )
    # Paw positions and stance are part of the supplied guide.
    feet = [(-32, 95), (33, 104)] if name == "left" else [(-19, 123), (45, 90)]
    for j, (x, y) in enumerate(feet):
        apex = x * sign
        p.group(f"{name}_paw_{j}", apex, y, name)
        p.oval(apex, y, 23, 12, "201718", sign * 18, dx=0, dy=0, grain=3, rounding=(0, 0, 0), name="paw")
        for k in range(3):
            u = apex + (k - 1) * 7
            p.oval(u, y + 5, 2, 5, "503938", -sign * 38, grain=2, name="claw" + str(k))


def build(poses):
    p = start()
    wood(p)
    for j, pose in enumerate(poses):
        name = "left" if j == 0 else "right"
        body(p, name, pose)
        head(p, name + "_head", (0, 0, 1, pose[3]), parent=name)
    # Branch crosses the nearer lower body on the left.
    p.group("foreground", 0, 260, "perch")
    s = p.soft(
        [
            (-25, 138),
            (41, 205),
            (110, 281),
            (162, 317),
            (229, 338),
            (215, 381),
            (150, 393),
            (62, 371),
            (-32, 328),
        ],
        "515131",
        dx=0,
        dy=0,
        rounding=(0, 0, 0),
        grain=[10, 1.3, 34, 1.96],
        name="moss",
    )
    mark(s, "sun", 9, 0, 1, 174, 62, 251, 92, 279, 156, 315, 226, 339)
    mark(s, "bark", 4, 0, 18, 211, 59, 269, 139, 323, 210, 353)
    for j in range(8):
        mark(s, f"line_{j}", 3, 0, -20, 208 + 12 * j, 84, 290 + 10 * j, 135, 311 + 10 * j, 218, 350 + 7 * j)
    # Local shadows at the branch contacts in the reference pose.
    bark = p.surfaces["perch_bark"]
    for k, x, y in [("left", 215, 328), ("right", 332, 384), ("tail", 403, 398)]:
        spot(bark, k, 33, 6, x, y, 0, 12)
    for key in ["left_bib", "right_bib"]:
        bib = p.surfaces[key]
        spot(bib, "fur_neck", 34, 10, 0, 43, 0)
        spot(bib, "fur_belly", 40, 11, 0, 106, 0)
    return p.data()


def align_features(scene, ref):
    # Match compact dark facial landmarks on both heads in the same way.
    # The contrast is measured against the surrounding fur at two scales.
    gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype("f")
    offsets = {}
    for label in ("left_head", "right_head"):
        mat = transform(label, scene["groups"])
        for part, radius, bound in [("nose", 3.3, 8), ("near_eye", 1.6, 5), ("far_eye", 1.6, 5)]:
            name = label + "_" + part
            obj = scene["surfaces"][name]
            pts = np.array(obj["outline"]).reshape(-1, 2)
            center = apply(mat, pts.mean(axis=0, keepdims=True))[0] * 2 - 0.5
            contrast = cv2.GaussianBlur(gray, (0, 0), radius * 2.5) - cv2.GaussianBlur(
                gray, (0, 0), radius * 0.68
            )
            y, x = np.indices(gray.shape)
            d2 = (x - center[0]) ** 2 + (y - center[1]) ** 2
            score = contrast - 9 * d2 / (bound**2)
            score[d2 > bound**2] = -np.inf
            j, i = np.unravel_index(score.argmax(), gray.shape)
            delta = np.linalg.solve(2 * mat[:2, :2], np.array([i, j]) - center)
            obj["outline"] = (pts + delta).round(3).ravel().tolist()
            offsets[name] = delta.round(3).tolist()
    return offsets


def dark_features(p, ref):
    # Use the dark core for small eye/nose surfaces, so blur at their edges
    # does not wash them out. Smooth low-order fits for the adjacent paws.
    for k, v in p["surfaces"]["wood_shade"]["tone"].items():
        if k.startswith(("sunspot_", "bokeh_")):
            p["surfaces"]["wood_shade"]["tone"][k] = np.clip(v, -26, 90).tolist()
    ids = visibility(p)
    for i, (key, obj) in enumerate(p["surfaces"].items(), 1):
        if key.endswith(("_eye", "_nose")):
            pts = ref[ids == i]
            obj["tone"]["base"] = np.percentile(pts, 15, axis=0).round().astype(int).tolist()
            for term in ("across", "down", "bend_x", "bend_y", "twist"):
                obj["tone"][term] = [int(v * 0.23) for v in obj["tone"][term]]
        if key.endswith(("_paw", "_bib")):
            for term in ("across", "down", "bend_x", "bend_y", "twist"):
                obj["tone"][term] = np.clip(obj["tone"][term], -19, 19).tolist()
            if key.endswith("_paw"):
                obj["tone"]["base"] = np.percentile(ref[ids == i], 36, axis=0).round().astype(int).tolist()


def guided(out):
    skill = load_skill()
    source = out / "reference.png"
    a = image(source)
    ref, _ = skill.reference(source)
    seed = start()
    head(seed, "seed", FIRST)
    template = seed.data()
    skill.fit_scene(template, ref)
    candidates = locate(a, template)
    best = candidates[0]
    poses = [FIRST, best[1:]]
    folder = out / "guided"
    folder.mkdir(exist_ok=True)
    save(folder / "head_template.json", template)
    save(
        folder / "instances.json",
        {"order": ["x", "y", "scale", "direction"], "given": FIRST, "found": poses[1], "search": candidates},
    )
    p = build(poses)
    p["groups"]["right_body_offset"] = {"parent": "right", "pivot": [0, 0], "shift": [0, 8], "turn_deg": -4}
    p["surfaces"]["right_rust"]["parent"] = "right_body_offset"
    p["groups"]["left_body_offset"] = {"parent": "left", "pivot": [0, 0], "shift": [0, -6], "turn_deg": 2}
    p["surfaces"]["left_bib"]["parent"] = "left_body_offset"
    for side in ["left", "right"]:
        coat = p["surfaces"][side + "_head_coat"]
        sign = 1 if side == "left" else -1
        for j, (u, v, w, h) in enumerate(
            [
                (-11, 15, 5, 13),
                (-25, 19, 4, 13),
                (35, 9, 3, 9),
                (40, 28, 4, 9),
                (7, 16, 6, 6),
                (14, 30, 14, 14),
                (19, 9, 4, 10),
            ]
        ):
            spot(coat, "mask_" + str(j), w, h, u * sign, v, 0)
        for j, x in enumerate([-32, -18, -9, 0, 9, 19, 26, 32]):
            mark(coat, "tuft_" + str(j), 1.54, 0, x * sign, -24, (x + 4) * sign, -12, (x + 6) * sign, 5)
        for key in ["cheek", "other_cheek", "muzzle", "coat"]:
            p["surfaces"][side + "_head_" + key]["grain"] = [12, 0.91, 52 * sign, 3.2, 343]

    save(folder / "guide.json", p)
    save(folder / "feature-offsets.json", align_features(p, ref))
    hidden = skill.fit_scene(p, ref)
    dark_features(p, ref)
    save(folder / "scene.json", p)
    p = read(folder / "scene.json")
    z = grid(folder / "tokens.json", compile_scene(p))
    first = decode(z)
    store(folder / "decoded.png", first)
    full = signal(p, size=545).round().astype(np.uint8)
    store(folder / "matched.png", full)
    matched = expand(grid(folder / "matched.tokens.json", quantize(full)))
    store(folder / "matched.decoded.png", matched)
    patch = {"groups/right_head/turn_deg": -15}
    save(folder / "edit.patch.json", patch)
    q = edited(p, patch)
    second = decode(compile_scene(q))
    store(folder / "edited.png", second)
    report = check_move(p, q, patch, first, second)
    report.update(
        visible=len(p["surfaces"]) - len(hidden),
        hidden=hidden,
        groups=len(p["groups"]),
        scene_bytes=(folder / "scene.json").stat().st_size,
        matched_vs_reference=measure(matched, a),
        fixed_vs_reference=measure(first, image(out / "input.png")),
    )
    save(folder / "metrics.json", report)
    print(report, flush=True)
    pred = image(out / "encoder/decoded.png")
    sheet(
        out / "paths.png",
        "Two red pandas   /   One decoder, different inputs",
        "The rightmost scene uses one supplied head, a detected second head, guided bodies and forest, and fitted colors.",
        [
            ("DreamLite2 at 256 px", image(out / "input.png")),
            ("Direct pixel round trip", image(out / "fixed.png")),
            ("Image encoder · clock", pred),
            ("Guided scene JSON", first),
        ],
    )
    sheet(
        out / "native.png",
        "Two red pandas   /   Full-frame reconstruction",
        "Both images use the 545 × 545 paper viewport. The structural reconstruction uses a hand-supplied guide and fitted tones.",
        [("DreamLite2", a), ("Guided scene before quantization", full)],
    )


if __name__ == "__main__":
    import sys

    guided(Path(sys.argv[1]))
