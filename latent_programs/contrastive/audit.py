"""Measure resemblance against the actual three registered inputs used by each fit."""

from functools import partial

from distinctive.audit import run

from . import fixed, generate
from .fit import view

if __name__ == "__main__":
    for i, m in enumerate((fixed, generate)):
        run(m, observer=partial(view, variant=i))
