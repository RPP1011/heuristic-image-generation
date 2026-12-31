"""Build the local, self-contained comparison from the two sets of saved programs."""

import base64
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path("cache/fullscene")


def packed(path):
    # The gallery is a compact preview. Exact PNGs stay in the cache.
    out = io.BytesIO()
    Image.open(path).save(out, format="WEBP", quality=91)
    return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode()


def main():
    rows = []
    for j, (a, b) in enumerate(
        zip(
            Path("run/fullscene_draws.jsonl").read_text().splitlines(),
            Path("run/continuum_draws.jsonl").read_text().splitlines(),
            strict=True,
        )
    ):
        r = json.loads(a)
        p = json.loads(b)["program"]
        assert (p["text"], p["seed"]) == (r["prompt"], r["seed"])
        r["direct"] = p
        r["images"] = [
            packed(ROOT / f"{p['seed']}-{j % 12}-{mode}.png")
            for mode in ["grid", "old", 0, 1, 2, 3, 4, 5]
        ]
        rows.append(r)
    page = Path(__file__).with_name("viewer.html").read_text()
    (ROOT / "gallery.html").write_text(
        page.replace("/*DATA*/[]", json.dumps(rows).replace("</", "<\\/"))
    )


if __name__ == "__main__":
    main()
