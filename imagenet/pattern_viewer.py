"""Build the interactive atlas using just Python's standard library."""

import json
from pathlib import Path

data = json.loads(Path("arrangements.json").read_text())
labels = json.loads(Path("labels.json").read_text())
for entry in data:
    entry["associations"] = [
        [labels[c][1].split(",")[0], v, n] for c, v, n in entry["associations"]
    ]
html = (
    Path("pattern_viewer.template")
    .read_text()
    .replace(
        "/*RECORDS*/", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    )
)
Path("patterns.html").write_text(html)
