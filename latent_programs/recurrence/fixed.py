"""Retain source triples, update the graph and re-align."""

from functools import partial

from quality.generate import main

from .data import FIXED as ROOT
from .generate import plan as generate
from .generate import vocab

plan = partial(generate, root=ROOT)
vocabulary = partial(vocab, ROOT, True)


if __name__ == "__main__":
    main(plan)
