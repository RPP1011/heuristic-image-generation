"""Package inference code and the separate evidence archive, without source photos."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .sources import HERE, RUN


def release(dest):
    dest.mkdir(parents=True, exist_ok=True)
    # Include just the modules used for inference, the preset, and decoder.
    with ZipFile(dest / "encoder.zip", "w", ZIP_DEFLATED) as z:
        for f in [
            *HERE.glob("*.py"),
            *HERE.glob("*.json"),
            *HERE.glob("*.md"),
        ]:
            z.write(f, "latent_programs/semantic_fit/" + f.name)
        for sub in ("tabby", "confluence", "sill"):
            for name in (
                "__init__.py",
                "program.py",
                "code.py",
                "lettering.py",
                "patterns.py",
                "refine.py",
                "fit.py",
                "check.py",
            ):
                f = Path(sub, name)
                if f.is_file():
                    z.write(f, "latent_programs/" + str(f))
        for f in [
            Path("run/book.npy"),
            Path("codec.py"),
            *sorted((RUN / "v2/model").glob("*")),
        ]:
            z.write(f, "latent_programs/" + str(f))
        z.write(
            HERE.parents[1]
            / ".agents/skills/latent-reconstruction/scripts/reconstruct.py",
            ".agents/skills/latent-reconstruction/scripts/reconstruct.py",
        )
        z.writestr(
            "README.txt",
            "From latent_programs, install numpy, scipy, opencv-python-headless and Pillow.\nRun python3 -B -m semantic_fit.encode --legacy /path/to/photo.jpg /path/to/new-output-folder\nThis is the inference package. See semantic_fit/README.md for full study details.\n",
        )
    with ZipFile(dest / "latents.zip", "w", ZIP_DEFLATED) as z:
        for f in sorted(RUN.rglob("*")):
            if f.is_file() and "model" not in f.parts:
                z.write(f, str(f.relative_to(RUN)))
        for p in [*HERE.glob("*.json"), *HERE.glob("*.md")]:
            z.write(p, p.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    release(cli.parse_args().out)
