"""Generate with refined support and fixed source triples."""

from functools import partial

from quality.generate import main
from recurrence.generate import plan as generate
from recurrence.generate import vocab

from .data import FIXED as ROOT

plan = partial(generate, root=ROOT)
vocabulary = partial(vocab, ROOT, True)


if __name__ == "__main__":
    main(plan)
