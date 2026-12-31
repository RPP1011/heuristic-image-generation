"""Repeat the first-subject edit on all 520 edge scenes."""

from affinity.edits import main
from contrastive.data import ROOT as PRIOR

from .generate import ROOT, plan

if __name__ == "__main__":
    main(ROOT, PRIOR, plan)
