"""Repeat the first-subject edit on all 520 gesture scenes."""

from affinity.edits import main

from .data import PARENT as PRIOR
from .generate import ROOT, plan

if __name__ == "__main__":
    main(ROOT, PRIOR, plan)
