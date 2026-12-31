"""Compare every occurrence to all three training observations around registration."""

from contours.audit import run

from . import fixed, generate
from .fit import view

if __name__ == "__main__":
    for m in (fixed, generate):
        run(m.ROOT, m.vocabulary, m.plan, view)
