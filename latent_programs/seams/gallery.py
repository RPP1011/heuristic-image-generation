"""First six fixed prompts in all four conditions, at native size."""

import io
import zipfile
from contextlib import ExitStack

from PIL import Image, ImageDraw, ImageFont

from affinity.generate import ROOT as PREVIOUS
from discovery.review import tasks

from . import aligned, direct, generate


def native():
    compare(
        "Boundaries, alignment and color   /   First six scenes in frozen order",
        [PREVIOUS, generate.ROOT, aligned.ROOT, direct.ROOT],
        ["Previous", "Fit boundaries", "Align local details", "Keep 8-bit color"],
        generate.ROOT,
    )


def compare(title, roots, captions, out):
    assert len(roots) == len(captions)
    result = Image.new("RGB", (32 + 266 * len(roots), 6 * 295 + 104), "#f4f2ec")

    def put(x, y, msg, size):
        ImageDraw.Draw(result).text(
            (x, y), msg, fill="#123933", font=ImageFont.load_default(size=size)
        )

    put(
        18,
        12,
        title,
        24,
    )
    with ExitStack() as stack:
        arcs = [stack.enter_context(zipfile.ZipFile(p / "images.zip")) for p in roots]
        for j, caption in enumerate(captions):
            put(18 + 266 * j, 52, caption, 17)
        for i, (key, (_, w, s)) in enumerate(list(tasks().items())[:6]):
            put(18, 85 + 295 * i, f"{key}    /    {' '.join(w)}    /    {s}", 16)
            for j, arc in enumerate(arcs):
                result.paste(
                    Image.open(io.BytesIO(arc.read(key + ".png"))),
                    (18 + 266 * j, 110 + 295 * i),
                )
    result.save(out / "native.png")


if __name__ == "__main__":
    native()
