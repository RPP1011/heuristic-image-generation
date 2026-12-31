"""Run the unchanged full evaluation schedule with the visibility edit."""

from quality.render import run

from .contact import ROOT, plan

if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    run(ROOT, plan)
