"""Repeat the first-subject edit on each of the 520 directional scenes."""

from affinity.edits import main
from recurrence.data import ROOT as PRIOR

from .generate import ROOT, plan

if __name__ == "__main__":
    main(ROOT, PRIOR, plan)
