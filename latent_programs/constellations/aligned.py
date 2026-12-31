"""Generate from the learned correspondence field and frozen observation triples."""

from functools import partial

from quality.generate import main
from recurrence.generate import plan as generate
from recurrence.generate import vocab

from .data import ALIGNED as ROOT

plan = partial(generate, root=ROOT)
vocabulary = partial(vocab, ROOT, True)


if __name__ == "__main__":
    main(plan)
