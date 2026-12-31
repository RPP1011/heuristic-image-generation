"""Generate from the fourth-observation occupancy predictor and fixed pose triples."""

from functools import partial

from quality.generate import main
from recurrence.generate import plan as generate
from recurrence.generate import vocab

from .data import SHAPE as ROOT

plan = partial(generate, root=ROOT)
vocabulary = partial(vocab, ROOT, True)


if __name__ == "__main__":
    main(plan)
