"""Keep the same single-term images and generate every paired scene twice."""

from quality.render import run

from . import generate, opposite

if __name__ == "__main__":
    opposite.ROOT.mkdir(exist_ok=True, parents=True)
    for model in (opposite, generate):
        run(model.ROOT, model.plan)
