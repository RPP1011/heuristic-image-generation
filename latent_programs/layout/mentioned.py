"""Index the available original terms without reading evaluation polygons."""

import json

from contours.stage import narratives
from discovery.review import SET
from referents.speech import cues

from .data import ROOT


def main():
    ids = json.loads((ROOT / "split.json").read_text())["test_ids"]
    spoken = narratives(set(ids))
    words = set(SET["words"])
    found = {}
    for uid, rows in sorted(spoken.items()):
        found[uid] = sorted({e[0] for e, _ in cues(rows, words)})
    assert set(found) <= set(ids)
    (ROOT / "mentions.json").write_text(json.dumps(found, indent=1) + "\n")
    print(len(found), sum(len(ws) >= 2 for ws in found.values()))


if __name__ == "__main__":
    main()
