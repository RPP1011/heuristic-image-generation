"""The offline editor embeds each region binding directly in its subject."""

from pathlib import Path

from quality.inspect import export

from .generate import plan

FOLDER = Path("cache/affinity")


def build(planner, folder, *, rows=None):
    export(planner, folder, rows=rows)
    path = folder / "scenes.html"
    page = (
        path.read_text()
        .replace("Explore the generated scenes", "Move a learned region")
        .replace(
            "Drag the center to move a part or a corner to reshape it. Changes go straight into the decoder.",
            "Choose Move region and drag a subject detail. The highlighted cells share a motion-based binding.",
        )
    )
    path.write_text(page)


if __name__ == "__main__":
    build(plan, FOLDER)
