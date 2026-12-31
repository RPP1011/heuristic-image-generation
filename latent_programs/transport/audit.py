"""Compare final pixels to all contributing observations before and after registration."""

from contours.audit import run
from recurrence.fit import view

from . import aligned, generate
from .register import registration

if __name__ == "__main__":
    for model in (aligned, generate):
        run(model.ROOT, model.vocabulary, model.plan, view, registration)
