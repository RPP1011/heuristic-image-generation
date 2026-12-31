"""Compare final pixels to all contributing observations before and after registration."""

from contours.audit import run

from . import fixed, generate
from .fit import view

if __name__ == "__main__":
    for model in (fixed, generate):
        run(model.ROOT, model.vocabulary, model.plan, view)
