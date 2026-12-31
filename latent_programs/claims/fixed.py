"""Generate from the new regions with fixed observation membership."""

from functools import partial

from quality.generate import main
from recurrence.generate import plan as generate
from recurrence.generate import vocab

from .data import FIXED as ROOT

plan = partial(generate, root=ROOT)
vocabulary = partial(vocab, ROOT, True)


if __name__ == "__main__":
    main(plan)
