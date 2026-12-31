"""Export inspectable code, geometry and a changed pose for three selected objects."""

import json
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from . import mesh
from .distance_eval import REPORT
from .fetch import ROOT
from .local import FILE, Local
from .repair_control import DEST
from .weight_board import MUTED, PAPER, TEAL, text


def main():
    rows = json.loads(REPORT.read_text())["cases"]
    control = json.loads(DEST.read_text())["cases"]
    with np.load(FILE) as w:
        model = Local(w)
    folder = ROOT / "distance_examples"
    folder.mkdir(exist_ok=True, parents=True)
    paths = []
    sheet = Image.new("RGB", (1300, 845), PAPER)
    d = ImageDraw.Draw(sheet)
    text(d, 29, 22, "One shape program, three ways to build the surface", 32, True)
    text(
        d,
        30,
        79,
        "Orange shows the selected pieces in their rest pose. The archive includes the translated edit and all three views.",
        18,
        False,
        MUTED,
    )
    for j, name in enumerate(
        ["Original density", "Density with repair", "Learned margin with repair"]
    ):
        text(d, 332 + 380 * j, 139, name, 21, True, TEAL, "mt")
    for k, i in enumerate((1482, 1537, 1511)):
        row = next(r for r in rows if r["id"] == i)
        row["scores"]["density_repair"] = next(r for r in control if r["id"] == i)[
            "scores"
        ]
        word = f"{row['command']:05b}"
        y = 178 + 206 * k
        text(d, 25, y + 52, f"#{i}", 21, True)
        text(d, 25, y + 99, word, 18, False, MUTED)
        for j, (method, label) in enumerate(
            [
                ("old", "original"),
                ("density_repair", "density"),
                ("repair", "repaired"),
                ("repair", "moved"),
            ]
        ):
            stem = folder / f"{i}_{label}"
            dx = row["shift_steps"]
            trace = mesh.save(
                model,
                bytes.fromhex(row["program"]),
                stem,
                3,
                mask=word,
                method=method,
                shift=[dx, 0, 0] if label == "moved" else None,
            )
            paths.extend(
                [stem.with_suffix(".json"), *(folder / name for name in trace["files"])]
            )
            if label == "moved":
                continue
            score = row["scores"][method]
            assert trace["fused"]["components"] == score["bodies"]
            x = 148 + j * 380
            with Image.open(stem.with_suffix(".views.png")) as views:
                for index in range(2):
                    a = 128 * index
                    crop = views.crop((a + 22, 29, a + 106, 99))
                    sheet.paste(
                        crop.resize((184, 154), Image.Resampling.NEAREST),
                        (x + 186 * index, y),
                    )
            n = score["bodies"]
            text(
                d,
                x + 184,
                y + 166,
                f"3D F1 {score['f1']:.1%}    /    {n} {'body' if n == 1 else 'bodies'}",
                17,
                False,
                MUTED,
                "mt",
            )
    text(
        d,
        28,
        806,
        "Selected examples include a chair, the largest F1 improvement and the largest decline for learned margins.",
        17,
        False,
        MUTED,
    )
    sheet.save(folder / "examples.png")
    with zipfile.ZipFile(ROOT / "surface_examples.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in paths + [folder / "examples.png"]:
            z.write(path, arcname=path.name)
        z.writestr(
            "README.txt",
            "Open the GLB for five editable pieces. OBJ contains the combined rest mesh. Each JSON records the program, pivots and selections. Original uses the previous density cutoff, density uses a tighter cutoff with local repair, repaired uses the learned signed margin with local repair, and moved applies the translation to this last method. These are synthetic inspection colors and normalized units. Connectivity and accurate surface reconstruction are separate tests. See https://github.com/RPP1011/Heuristic-Learning/blob/latent-programs/latent_programs/assembly/DISTANCE.md\n",
        )


if __name__ == "__main__":
    main()
