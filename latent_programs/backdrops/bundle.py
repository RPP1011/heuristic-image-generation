"""Pack only the code and weights needed to generate and edit new scenes."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = [
    "codec.py",
    "assemblies/relations.py",
    "assemblies/studio.html",
    "discovery/corpus.py",
    "discovery/editor.html",
    "discovery/editor.py",
    "discovery/generate.py",
    "discovery/geometry.py",
    "discovery/learn.py",
    "discovery/lighting.py",
    "discovery/tiles.py",
    "discovery/wordplan.js",
    "discovery/requirements.txt",
    "quality/generate.py",
    "quality/restore.py",
    "quality/filter.js",
    "quality/inspect.py",
    "quality/inspect.js",
    "contours/generate.py",
    "contours/focus.py",
    "contours/requirements.txt",
    "affinity/generate.py",
    "affinity/inspect.py",
    "gestures/generate.py",
    "gestures/inspect.py",
    "gestures/light.py",
    "referents/generate.py",
    "backdrops/data.py",
    "backdrops/direct.py",
    "backdrops/generate.py",
    "backdrops/guided.py",
    "backdrops/haar.py",
    "backdrops/inspect.py",
    "backdrops/mean.py",
    "backdrops/studio.py",
    "backdrops/uniform.py",
    "run/assemblies/trained.json",
    "run/book.npy",
    "run/discovery/neighbors.npz",
    "run/discovery/spatial.json",
    "run/gestures/light/weights.json",
    "run/quality/filter/weights.json",
    "run/referents/base.npz",
    "run/referents/lessons.npz",
    "run/backdrops/base.npz",
    "run/backdrops/lessons.npz",
    "run/backdrops/weights.json",
]


def write(path, *, files=FILES, guide="backdrops/STUDIO.md"):
    entries = {name: Path(name).read_bytes() for name in files}
    for folder in {Path(p).parent for p in entries if p.endswith(".py") and "/" in p}:
        init = folder / "__init__.py"
        entries[str(init)] = init.read_bytes() if init.exists() else b""
    entries["README.md"] = Path(guide).read_bytes()
    entries["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(entries.items())
    ).encode()
    with ZipFile(path, "w") as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(
                ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=6
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    write(parser.parse_args().out)
