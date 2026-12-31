"""Compare seeded whole-grid generations with their original layout-matched baseline."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from continuum.generate import Canvas

ROOT = Path("cache/fullscene")
PROMPTS = Path("fullscene/examples.txt").read_text().splitlines()


def board(seed, items, folder):
    page = Image.new("RGB", (1000, 1282), "#f5f6f2")
    pen = ImageDraw.Draw(page)

    def label(x, y, t, sz=18, bold=False):
        font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", sz)
        pen.text((x, y), t, font=font, fill="#143935")

    label(26, 17, "Single-grid text generation", 30, True)
    label(
        26,
        65,
        f"Seed {seed}  /  Left to right in each pair    Original sampler   →   Learned color splits",
        19,
    )
    for i, (text, old, new) in enumerate(items):
        x = 26 + (i % 3) * 323
        y = 119 + (i // 3) * 289
        words = text.split()
        lines = [""]
        for w in words:
            if len(lines[-1]) + len(w) > 31:
                lines.append("")
            lines[-1] = (lines[-1] + " " + w).strip()
        label(x, y, "\n".join(lines), 15, True)
        for j, img in enumerate((old, new)):
            page.paste(
                img.resize((148, 148), Image.Resampling.NEAREST), (x + j * 153, y + 55)
            )
        label(x, y + 212, "Original", 14)
        label(x + 153, y + 212, "Single grid", 14)
    page.save(folder / f"direct{seed}.png")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    gen = Canvas()
    results = []
    for seed in range(3):
        items = []
        for i, text in enumerate(PROMPTS):
            old, source = gen.prior.generate(text, seed=seed)
            new, p = gen.sample(text, seed)
            assert p["layout"] == source["layout"]
            np.testing.assert_array_equal(new, gen.replay(p))
            a, b = gen.decode(old), gen.decode(new)
            for name, image in [("old", a), ("grid", b)]:
                image.save(ROOT / f"{seed}-{i}-{name}.png")
            items.append((text, a, b))
            results.append(
                {"program": p, "sha256": hashlib.sha256(b.tobytes()).hexdigest()}
            )
        board(seed, items, ROOT)
    Path("run/continuum_draws.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in results)
    )


if __name__ == "__main__":
    main()
