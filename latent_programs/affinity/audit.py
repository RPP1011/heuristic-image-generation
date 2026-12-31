"""Use identical canonical and registered foreground checks for the new estimator."""

from contours.audit import run

from .fit import view
from .generate import ROOT, plan, vocabulary

if __name__ == "__main__":
    run(ROOT, vocabulary, plan, view)
