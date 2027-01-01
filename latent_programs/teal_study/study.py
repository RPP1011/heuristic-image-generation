"""Render a scene first. Measure against the paper only in the separate compare step."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from codec import encode
from confluence.code import book, decode
from dream_manual.grids import check, expand, quantize
from dream_manual.studio import save, store
from tabby.program import compile_scene, edited, signal, visibility

from .ceiling import nearest
from .portrait import make


def read(path):
    return json.loads(path.read_bytes())


def image(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def grid(path, z):
    path.write_text(json.dumps(z, separators=(",", ":")) + "\n")
    return read(path)


def native(p):
    return signal(p, size=356)[:, 56:300].round().astype(np.uint8)


def render(out):
    out.mkdir(parents=True, exist_ok=True)
    save(out / "scene.json", make())
    p = read(out / "scene.json")
    field = native(p)
    store(out / "matched.png", field)
    z = grid(out / "matched.tokens.json", quantize(field))
    store(out / "matched.decoded.png", expand(z))
    data = signal(p)
    store(out / "direct.png", data)
    strict = grid(out / "tokens.json", compile_scene(p))
    assert strict["tokens"] == encode(data[None], book())[0].tolist()
    full = decode(strict)
    store(out / "decoded.png", full)
    check(out)
    patch = {"surfaces/blouse_silk/tone/base": [107, 46, 61]}
    save(out / "edit.patch.json", patch)
    q = edited(p, patch)
    after = decode(compile_scene(q))
    store(out / "edited.png", after)
    mask = visibility(p) == list(p["surfaces"]).index("blouse_silk") + 1
    support = mask.reshape(64, 8, 64, 8).any((1, 3)).repeat(4, 0).repeat(4, 1)
    changed = (after != full).any(2)
    assert changed.any() and not (changed & ~support).any()
    surfaces = list(p["surfaces"].values())
    stats = {
        "groups": len(p["groups"]),
        "surfaces": len(surfaces),
        "marks": sum(len(o.get("marks", {})) for o in surfaces),
        "lights": sum(len(o.get("light", {})) for o in surfaces),
        "scene_json_bytes": (out / "scene.json").stat().st_size,
        "changed_pixels": int(changed.sum()),
        "outside_blouse_blocks": int((changed & ~support).sum()),
        "strict_rgb_sha256": sha256(full.tobytes()).hexdigest(),
        "native_rgb_sha256": sha256(field.tobytes()).hexdigest(),
    }
    save(out / "record.json", stats)
    print(stats, flush=True)


def measure(a, b):
    delta = a.astype(float) - b
    mse = float((delta**2).mean())
    return {
        "mae": round(float(np.abs(delta).mean()), 5),
        "rmse": round(mse**0.5, 5),
        "mse": round(mse, 5),
        "psnr_db": round(float(10 * np.log10(255**2 / mse)), 5) if mse else None,
    }


def scores(panels):
    pairs = {
        key + "_vs_reference": measure(data, panels["reference"])
        for key, data in panels.items()
        if key != "reference"
    }
    pairs["decoded_vs_direct"] = measure(panels["decoded"], panels["direct"])
    pairs["decoded_vs_roundtrip"] = measure(panels["decoded"], panels["roundtrip"])
    return pairs


def sheet(path, title, subtitle, panels):
    w, h = panels[0][1].shape[1::-1]
    gap = 13
    margin = 22
    frame = Image.new("RGB", (margin * 2 + len(panels) * (w + gap) - gap, h + 131), "#f7f6f0")
    draw = ImageDraw.Draw(frame)
    for line, size, y, bold in [(title, 24, 15, True), (subtitle, 15, 49, False)]:
        font = ImageFont.truetype("tabby/fonts/OpenSans-" + ("Bold" if bold else "Regular") + ".ttf", size)
        draw.text((margin, y), line, font=font, fill="#14393e" if bold else "#50676a")
    font = ImageFont.truetype("tabby/fonts/OpenSans-Bold.ttf", 15)
    for i, (label, data) in enumerate(panels):
        x = margin + i * (w + gap)
        assert data.shape == (h, w, 3)
        assert draw.textlength(label, font=font) < w
        draw.text((x, 83), label, font=font, fill="#11535a")
        frame.paste(Image.fromarray(data), (x, 110))
    frame.save(path)


def control(folder, a, strict):
    folder.mkdir(exist_ok=True)
    store(folder / "reference.png", a)
    z = quantize(a)
    best = nearest(a)
    if strict:
        z = {"tokens": z["tokens"]}
        optimal = {"tokens": best.tolist()}
        load = decode
    else:
        optimal = {"width": 244, "height": 356, "tokens": best.tolist()}
        load = expand
    regular = load(grid(folder / "reference.tokens.json", z))
    nearest_image = load(grid(folder / "optimal.tokens.json", optimal))
    for name, x in [("roundtrip", regular), ("optimal", nearest_image)]:
        store(folder / (name + ".png"), x)

    def block_error(x):
        h, w = a.shape[:2]
        return ((x.astype(np.int32) - a) ** 2).reshape(h // 4, 4, w // 4, 4, 3).sum((1, 3, 4))

    assert (block_error(nearest_image) <= block_error(regular)).all()
    return {"reference": a, "roundtrip": regular, "optimal": nearest_image}


def compare(out, ref, previous, planner):
    # Re-read all outputs. No target is passed to the authoring module.
    source = image(ref)
    assert source.shape == (356, 244, 3)
    check(out)
    report = {
        "source": "DreamLite2 v3, Fig. 2a, PDF object 1121, page 5",
        "url": "https://arxiv.org/pdf/2612.12225v3#page=5",
        "ref_rgb_sha256": sha256(source.tobytes()).hexdigest(),
    }
    inputs = {"previous": read(previous), "planner": read(planner)}
    for key, p in inputs.items():
        save(out / (key + ".scene.json"), p)
    for strict in (False, True):
        key = "fixed" if strict else "matched"
        if strict:
            a = cv2.resize(
                np.pad(source, ((0, 0), (56, 56), (0, 0)), mode="edge"),
                (256, 256),
                interpolation=cv2.INTER_AREA,
            )
            panels = {"direct": image(out / "direct.png"), "decoded": image(out / "decoded.png")}
            left, right, top, bottom = 40, 216, 58, 147
            face_left, face_right = 99, 167
        else:
            a = source
            panels = {"direct": image(out / "matched.png"), "decoded": image(out / "matched.decoded.png")}
            left, right, top, bottom = 0, 244, 80, 204
            face_left, face_right = 81, 176
        for name, p in inputs.items():
            x = signal(p).round().astype(np.uint8) if strict else native(p)
            panels[name + "_direct"] = x
            panels[name] = decode(compile_scene(p)) if strict else expand(quantize(x))
        panels.update(control(out / ("control-" + key), a, strict))
        views = {n: v[:, left:right] for n, v in panels.items()}
        faces = {n: v[top:bottom, face_left:face_right] for n, v in panels.items()}
        report[key] = {
            "whole": scores(views),
            "face": scores(faces),
            "portrait_x_range": [left, right],
            "face_xyxy": [face_left, top, face_right, bottom],
        }
        print(key, report[key]["whole"], flush=True)
        labels = [
            ("Prompt planner", "planner"),
            ("Earlier manual", "previous"),
            ("Revised direct", "direct"),
            ("Revised decoded", "decoded"),
            ("DreamLite2", "reference"),
        ]
        sheet(
            out / ("fixed.png" if strict else "comparison.png"),
            "Teal blouse   /   One prompt, three scene descriptions",
            "Each panel shows the central 176 × 256 pixels of a 256 × 256 frame. The reference is reduced for this test."
            if strict
            else "244 × 356 pixels per panel, matching the paper. The first two panels use the same block codec as the fourth.",
            [(label, views[k]) for label, k in labels],
        )
        if not strict:
            sheet(
                out / "decoder-control.png",
                "What can the decoder preserve?",
                "The last two panels encode the paper image directly. Neither provides any input to the revised scene.",
                [
                    (label, panels[k])
                    for label, k in [
                        ("Revised direct", "direct"),
                        ("Revised decoded", "decoded"),
                        ("DreamLite2", "reference"),
                        ("Reference decoded", "roundtrip"),
                        ("Lowest possible RMSE", "optimal"),
                    ]
                ],
            )
            close = []
            for label, k in [
                ("Revised direct", "direct"),
                ("Revised decoded", "decoded"),
                ("DreamLite2", "reference"),
                ("Reference decoded", "roundtrip"),
            ]:
                detail = panels[k][68:212, 61:193]
                close.append((label, detail.repeat(2, 0).repeat(2, 1)))
            sheet(
                out / "faces.png",
                "Face detail   /   2× pixel view",
                "Exact pixel replication for inspection. The two images on the right use the paper as the source.",
                close,
            )
        save(out / "metrics.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compare", type=Path, nargs=3, metavar=("PAPER", "PREVIOUS_SCENE", "PLANNER_SCENE"))
    args = parser.parse_args()
    if args.compare:
        compare(args.out, *args.compare)
    else:
        render(args.out)


if __name__ == "__main__":
    main()
