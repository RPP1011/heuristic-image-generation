"""Compare all 720 subjects per variant with their contributors."""

from contours.audit import run

from . import generate, shape
from .fit import view

if __name__ == "__main__":
    for m in (shape, generate):
        run(m.ROOT, m.vocabulary, m.plan, view)
