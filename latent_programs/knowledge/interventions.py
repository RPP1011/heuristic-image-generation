"""Check every learned term. Preserve zero effects as failures of control."""

import json
import time
from dataclasses import asdict

import numpy as np
from PIL import Image, ImageDraw

from .model import Knowledge
from .render import Program, base, decoder, generate, intervene, replay
from .study import OUT, nouns


def check(p):
    z, image = replay(p)
    mask = np.zeros((32, 32), bool)
    mask.ravel()[list(p.cells)] = True
    original = base(p.seed)
    changed = np.any(image != decoder().decode(original), axis=-1)
    outside = ~mask.repeat(4, 0).repeat(4, 1)
    if changed[outside].any() or not np.array_equal(z[~mask], original[~mask]):
        raise AssertionError("edit escaped the predicted support")
    return image, int(changed.sum())


def main():
    model = Knowledge.load(OUT / "memory.npz")
    words = sorted(set(model.words) - {""})
    lex = nouns()
    manual = Program(23, (17, 18, 49, 50), (4, -2, 1), 1)
    _, manual_pixels = check(manual)
    results = []
    picks = set(np.linspace(0, len(words) - 1, 8, dtype=int))
    board = Image.new("RGB", (4 * 138, 8 * 150), (245, 244, 240))
    draw = ImageDraw.Draw(board)
    timings = []
    for _ in range(2):
        start = time.perf_counter()
        dist = np.stack([model.predict("color", w) for w in words])
        timings.append(time.perf_counter() - start)
        if len(timings) == 1:
            cold = dist
        elif not np.array_equal(cold, dist):
            raise AssertionError("cache changed the prediction")
    for j, w in enumerate(words):
        other = words[(j + len(words) // 2) % len(words)]
        a = generate(model, w, seed=j % 8)
        b = intervene(model, a, other)
        first, n = check(a)
        second, _ = check(b)
        if not np.array_equal(
            first, replay(Program(**json.loads(json.dumps(asdict(a)))))[1]
        ):
            raise AssertionError("non-replayable program")
        diff = np.any(first != second, axis=2)
        results.append(
            {
                "word": w,
                "substitute": other,
                "noun": w in lex,
                "cells": len(a.cells),
                "changed": n,
                "swap": int(diff.sum()),
                "seed": a.seed,
            }
        )
        if j in picks:
            y = 150 * (len([i for i in picks if i < j]))
            for c, (label, im) in enumerate(
                (
                    ("base", decoder().decode(base(a.seed))),
                    (w, first),
                    (other, second),
                    (
                        "changed pixels",
                        np.repeat((diff * 255).astype("u1")[:, :, None], 3, 2),
                    ),
                )
            ):
                draw.text((138 * c + 5, y + 2), label, fill="#172439")
                board.paste(Image.fromarray(im), (138 * c + 5, y + 18))
    board.save(OUT / "swaps.png")
    report = {
        "manual": asdict(manual),
        "manual_pixels": manual_pixels,
        "terms": len(words),
        "cold_warm_seconds": timings,
        "identical_substitutions": sum(r["swap"] == 0 for r in results),
        "unchanged_from_base": sum(r["changed"] == 0 for r in results),
        "noun_swaps": sum(r["swap"] > 0 and r["noun"] for r in results),
        "nouns": sum(r["noun"] for r in results),
    }
    print(report)
    report["cases"] = results
    (OUT / "interventions.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
