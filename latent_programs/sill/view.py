"""Offline viewer for a one-feature inverse problem."""

import base64
import json
from pathlib import Path

from codec import GAIN
from confluence.code import book

from .assess import OUT
from .fit import NAMES


def logic():
    source = Path("confluence/solver.js").read_text()
    decode = source[source.index("function decode({tokens})") :]
    constants = json.dumps(
        {"gains": GAIN.tolist(), "book": book().ravel().tolist()}, separators=(",", ":")
    )
    return (
        "const {gains,book}="
        + constants
        + ";\n"
        + next(s for s in source.splitlines() if s.startswith("const even ="))
        + "\n"
        + Path("sill/compile.js").read_text()
        + "\n"
        + decode
    )


def presets():
    return {
        name: json.loads((OUT / (name + ".json")).read_text())
        for name in NAMES + ["shade"]
    }


def export():
    page = Path("sill/view.html").read_text()
    page = page.replace("__LOGIC__", logic()).replace(
        "__PROGRAMS__", json.dumps(presets())
    )
    image = base64.b64encode(Path("run/one_to_one/reference.png").read_bytes()).decode()
    (OUT / "inspect.html").write_text(page.replace("__TARGET__", image))


if __name__ == "__main__":
    export()
