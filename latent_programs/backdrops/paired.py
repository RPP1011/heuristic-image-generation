"""Evaluate the previous subjects in both background conditions."""

from quality.render import run

from . import guided, uniform

if __name__ == "__main__":
    guided.ROOT.mkdir(exist_ok=True, parents=True)
    uniform.ROOT.mkdir(exist_ok=True, parents=True)
    for model in (uniform, guided):
        run(model.ROOT, model.plan)
