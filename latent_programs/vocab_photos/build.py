"""Load the standalone photo-derived Tabby subject subtrees. Requires no source frames."""

import json
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / "run/vocab_photos/subjects.json"


def entries():
    return json.loads(LIBRARY.read_bytes())
