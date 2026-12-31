"""Diagnostic for collisions between generated outputs. This is not an alignment judge."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from generate import DEFAULT, SEEDS, metadata
from PIL import Image

from program import Model, tokens


def coverage(folder):
    model = Model()
    prompts = metadata(folder)
    groups = defaultdict(set)
    keys = defaultdict(set)
    for i, raw in enumerate(prompts):
        item = json.loads(raw)
        signature = tuple(w for w in tokens(item["prompt"]) if w in model.lex)
        hashes = tuple(
            sha256(
                Image.open(
                    folder / "images" / f"{i:05}" / "samples" / f"{k:04}.png"
                ).tobytes()
            ).digest()
            for k in range(len(SEEDS))
        )
        for category in [item["tag"], "all"]:
            groups[category].add(hashes)
            keys[category].add(signature)
    return {
        k: {
            "unique_prompt_token_sets": len(keys[k]),
            "unique_four_image_sets_in_seed_order": len(v),
            "unique_images": len({x for row in v for x in row}),
        }
        for k, v in groups.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(coverage(args.out), indent=2))
