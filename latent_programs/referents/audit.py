"""Publish every linked edit and compare every subject to its contributing views."""

from affinity.edits import main
from contours.audit import run
from seams import generate as previous

from . import fixed, generate
from .fit import view

if __name__ == "__main__":
    for old, new in [(previous, fixed), (fixed, generate)]:
        main(new.ROOT, old.ROOT, new.plan)
        run(new.ROOT, new.vocabulary, new.plan, view)
