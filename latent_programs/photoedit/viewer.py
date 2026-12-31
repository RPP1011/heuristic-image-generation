"""Build a private offline inspector for every automatic single-photo edit."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from photoedit.photos import PHOTOS, ROOT, cases, mask


def uri(image, binary=False):
    image.thumbnail(
        (400, 360), Image.Resampling.NEAREST if binary else Image.Resampling.LANCZOS
    )
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", quality=82, lossless=binary)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()


def main():
    report = json.loads(Path("run/photoedit.json").read_text())
    for r, (im, ann, _) in zip(report["cases"], cases(), strict=True):
        assert r["annotation"] == ann["id"]
        rgb = Image.open(PHOTOS / im["file_name"]).convert("RGB")
        truth = mask(im, ann)
        source = np.asarray(rgb).astype(np.int16)
        r["original"] = uri(rgb)
        folder = ROOT / str(r["photo"])
        for name, s in r["scores"].items():
            out = Image.open(folder / (name + ".png"))
            changed = abs(np.asarray(out) - source).max(2) >= 20
            colors = np.array(
                [[38, 44, 48], [140, 151, 161], [252, 136, 78], [43, 224, 163]],
                np.uint8,
            )
            labels = colors[truth.astype(np.uint8) + 2 * changed]
            s["map"] = uri(Image.fromarray(labels), True)
            s["image"] = uri(out)
            s["trace"] = json.loads((folder / (name + ".json")).read_text())
    template = Path(__file__).with_name("viewer.html").read_text()
    payload = json.dumps(report["cases"], separators=(",", ":")).replace("<", "\\u003c")
    (ROOT / "viewer.html").write_text(template.replace("/*ROWS*/null", payload))


if __name__ == "__main__":
    main()
