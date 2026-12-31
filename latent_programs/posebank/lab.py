"""Build an offline lab from one packed bank and the project's standard JS renderer."""

import base64
import json
import re
import sys
from pathlib import Path

from .install import OUT, install

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def package(dest):
    modules = {}

    def collect(path):
        path = path.resolve()
        name = path.relative_to(ROOT).as_posix().removeprefix("latent_programs/")
        if name not in modules:

            def replace(m):
                return 'from "' + collect(path.parent / m[1]) + '"'

            source = re.sub(r'from "(\.[^"]+\.mjs)"', replace, path.read_text())
            modules[name] = (
                "data:text/javascript;base64,"
                + base64.b64encode(source.encode()).decode()
            )
        return name

    collect(BASE / "lab.mjs")
    html = (
        (BASE / "lab.html")
        .read_text()
        .replace("__IMPORTS__", json.dumps({"imports": modules}))
    )
    names = list(json.loads((OUT / "sections.json").read_bytes()))
    packed = base64.b64encode(install()).decode()
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(
        html.replace("__BANK__", packed).replace("__SPLIT__", json.dumps(names))
    )
    print(dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    package(Path(sys.argv[1]))
