"""The same fixed intervention across every generated foreground."""

from affinity.edits import main
from affinity.generate import ROOT as PRIOR

from .generate import ROOT, plan

if __name__ == "__main__":
    main(ROOT, PRIOR, plan)
