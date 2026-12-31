"""Second paired lighting condition, on exactly the same 520 scenes."""

from quality.render import run

from .light import ROOT, plan

if __name__ == "__main__":
    run(ROOT, plan)
