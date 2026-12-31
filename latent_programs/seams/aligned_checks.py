"""Repeat edit tests and compare each foreground to its actual contributors."""

from affinity.edits import main
from contours.audit import run

from . import aligned, generate
from .fit import view
from .refine import refine

if __name__ == "__main__":
    main(aligned.ROOT, generate.ROOT, aligned.plan)
    run(aligned.ROOT, aligned.vocabulary, aligned.plan, view, refine)
