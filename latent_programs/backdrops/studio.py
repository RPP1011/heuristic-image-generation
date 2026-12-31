"""Build a small standalone geometry editor for fresh prompts and a seed."""

import argparse
import json
import re
from pathlib import Path

from quality.generate import DIRECTIONS
from quality.inspect import compact as encode

from .generate import vocabulary
from .inspect import build, compact


def render(prompts, seed, folder):
    if not 0 <= seed < 2**32:
        raise ValueError("Choose a seed between 0 and 4294967295")
    if not prompts:
        raise ValueError("Supply at least one prompt")
    rows = []
    for i, prompt in enumerate(prompts, 1):
        # Use normalized tokens for display as well as planning.
        clean = re.findall("[a-z]+", prompt.lower())
        job = (f"scene {i}", ("custom", clean, seed))
        rows.append(encode(job, planner=compact))
    build(folder, rows=rows)
    return folder / "scenes.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*", help="One or more quoted prompts")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", type=Path, default=Path("studio"))
    parser.add_argument(
        "--words", action="store_true", help="List terms and spatial relations"
    )
    args = parser.parse_args()
    if args.words:
        print("Terms\n" + " ".join(sorted(vocabulary())))
        print("\nRelations\n" + " ".join(sorted(json.loads(DIRECTIONS.read_text()))))
        return
    try:
        path = render(args.prompts, args.seed, args.out)
    except ValueError as e:
        parser.error(f"{e}. Use --words to see the vocabulary.")
    print(path.resolve())


if __name__ == "__main__":
    main()
