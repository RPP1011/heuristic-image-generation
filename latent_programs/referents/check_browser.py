"""Recompute both sets of images offline and test the geometry editor."""

from affinity.check_browser import check_regions
from quality.check_browser import main
from seams.check_browser import verify

from . import direct, fixed, generate
from .data import CACHE

if __name__ == "__main__":
    verify(generate, fixed, direct, CACHE)
    check_regions(generate.plan, CACHE)
    main(generate.plan, CACHE)
