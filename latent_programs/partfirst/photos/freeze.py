"""Lock this fit and evaluator before opening the query photographs."""
import hashlib
import json
from pathlib import Path

from .data import OUT, WORDS, roster
from .score import verify


def freeze():
    code = Path("partfirst/photos")
    files = [OUT/"programs.json", code/"PROTOCOL.md", code/"render.mjs",
             Path("../docs/renderer.mjs"), Path("../docs/generator/draw.mjs"),
             Path("discovery/hidden.py"), *sorted(code.glob("*.py"))]
    train = roster(False)
    assert set(train).isdisjoint(roster(True))
    programs = json.loads(files[0].read_bytes())["programs"]
    assert list(programs) == WORDS
    for word, row in programs.items():
        verify(word, row, train)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT/"freeze.json").write_text(json.dumps(hashes, indent=2)+"\n")
    print("Program SHA256", hashes[str(files[0])], flush=True)


if __name__ == "__main__":
    freeze()
