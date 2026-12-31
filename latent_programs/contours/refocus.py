"""All fixed prompts. Sole intervention is in the background group."""

from quality.render import run

from .focus import ROOT, plan

if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    run(ROOT, plan)
