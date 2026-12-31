"""Evaluate the previous subjects in both background conditions."""

from quality.render import run

from . import generate, mean

if __name__ == "__main__":
    mean.ROOT.mkdir(exist_ok=True, parents=True)
    for model in (mean, generate):
        run(model.ROOT, model.plan)
