"""Decoder-only geometry checks and a fixed visual record of all hand edits."""

import json

from PIL import Image, ImageDraw, ImageFont

from .corpus import OUT
from .geometry import decode, examples


def check():
    cases = examples()
    (OUT / "manual.json").write_text(json.dumps(cases, indent=1) + "\n")
    views = {k: decode(z) for k, z in cases.items()}
    report = {}
    for name, image in views.items():
        delta = (image != views["original"]).any(-1)
        count = delta.reshape(2, 96, 2, 96).sum((1, 3))
        report[name] = count.tolist()
        if name.startswith("shared"):
            assert count[0, 0] and count[0, 1] and not count[1].any()
        elif name == "parent":
            assert count[0, 0] and count[1, 0] and not count[:, 1].any()
        elif name != "original":
            assert count[0, 0] and count.sum() == count[0, 0]
        assert len(cases[name]["groups"]) == 2
    (OUT / "scope.json").write_text(json.dumps(report, indent=2) + "\n")
    out = Image.new("RGB", (900, 571), "#f7f6ef")
    d = ImageDraw.Draw(out)

    def title(x, y, label, size):
        d.text((x, y), label, font=ImageFont.load_default(size=size), fill="#133f3b")

    title(20, 16, "Geometry written directly into the latent space", 26)
    title(
        20,
        58,
        "One address changes in the first four edits. The last two edits affect both uses of the teal type.",
        16,
    )
    names = [
        "Original",
        "Move one",
        "Rotate one",
        "Resize one",
        "Reshape one",
        "Transform parent",
        "Rotate shared type",
        "Reshape shared type",
    ]
    for i, (label, im) in enumerate(zip(names, views.values(), strict=True)):
        x = 21 + 220 * (i % 4)
        y = 96 + 232 * (i // 4)
        out.paste(Image.fromarray(im), (x, y))
        title(x, y + 198, label, 17)
    out.save(OUT / "geometry.png")
    print(report)


if __name__ == "__main__":
    check()
