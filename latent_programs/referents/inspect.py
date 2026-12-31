"""Explore both sets of geometry and the effects of changing them by hand."""

from seams.inspect import build

from . import fixed, generate
from .data import CACHE

if __name__ == "__main__":
    build(
        generate,
        fixed,
        CACHE,
        labels={
            "Explore object boundaries": "Explore the two groupings",
            "Alignment <select": "Training photos <select",
            "Video landmarks": "Regrouped",
            "Original alignment": "Fixed triples",
            "Changing the alignment": "Changing the grouping",
        },
    )
