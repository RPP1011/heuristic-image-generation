"""Export a read-only comparison of the scene renderer and the actual decoder."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from codec import GAIN, encode
from confluence.code import book, decode
from tabby.program import signal, visibility


def png(a):
    buf = BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def trace(root, name):
    p = json.loads((root / "scene.json").read_text())
    field = signal(p)
    z = {"tokens": encode(field[None], book())[0].tolist()}
    after = decode(z)
    np.testing.assert_array_equal(after, np.asarray(Image.open(root / (name + ".png"))))
    mask = visibility(p)
    assert mask.max() < 256
    return {
        "before": png(field.round().astype("u1")),
        "after": png(after),
        "owners": base64.b64encode(mask.astype("u1").tobytes()).decode(),
        "names": [""] + list(p["surfaces"]),
        "tokens": z["tokens"],
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    data = {
        "Zebra": trace(Path("run/stripes"), "zebra"),
        "Tabby": trace(Path("run/tabby"), "tabby"),
        "gain": GAIN.tolist(),
    }
    template = Path(__file__).with_suffix(".html").read_text()
    out.write_text(
        template.replace("/*EXAMPLES*/", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    run()
