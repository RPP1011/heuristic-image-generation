"""Build the self-contained HTML viewers from the bundled parameters."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEMOS = [
    ("atelier", ["viewer.py", "."], "fashion_lab.html"),
    ("shoe_generator", ["viewer.py"], "shoe_lab.html"),
    ("shoe_disentanglement", ["build.py"], "shoe_controls.html"),
    ("latent_programs", ["build.py"], "inspector.html"),
]

if __name__ == "__main__":
    for directory, args, output in DEMOS:
        folder = ROOT / directory
        subprocess.run([sys.executable, *args], cwd=folder, check=True)
        page = folder / output
        if not page.exists() or page.stat().st_size < 100000:
            raise RuntimeError(f"Missing or incomplete demo at {page}")
        print(page)
        if directory == "latent_programs":
            rules = folder / "rule_explorer.html"
            if not rules.exists() or rules.stat().st_size < 100000:
                raise RuntimeError(f"Missing or incomplete demo at {rules}")
            print(rules)
            evolution = folder / "evolution.html"
            if not evolution.exists() or evolution.stat().st_size < 100000:
                raise RuntimeError(f"Missing or incomplete demo at {evolution}")
            print(evolution)
            prediction = folder / "prediction.html"
            if not prediction.exists() or prediction.stat().st_size < 100000:
                raise RuntimeError(f"Missing or incomplete demo at {prediction}")
            print(prediction)
            objects = folder / "objects.html"
            if not objects.exists() or objects.stat().st_size < 100000:
                raise RuntimeError(f"Missing or incomplete demo at {objects}")
            print(objects)
