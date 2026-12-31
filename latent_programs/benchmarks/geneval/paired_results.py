"""Report paired detection of the largest annotated class, with and without coding."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def compare(path):
    pairs = defaultdict(dict)
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        image, _, name = Path(row["filename"]).parts[-3:]
        if name in pairs[image]:
            raise ValueError("duplicate result")
        pairs[image][name] = row
    if len(pairs) != 96:
        raise ValueError("incomplete control run")
    counts = Counter()
    for pair in pairs.values():
        x, y = pair["0000.png"], pair["0001.png"]
        if x["metadata"] != y["metadata"]:
            raise ValueError("mismatched labels")
        counts[(x["correct"], y["correct"])] += 1
    return {
        "count": len(pairs),
        "both": counts[True, True],
        "original_only": counts[True, False],
        "reconstruction_only": counts[False, True],
        "neither": counts[False, False],
    }


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1]), indent=2))
