"""Generate all 520 scenes for each condition. Include every reference attempt."""

from quality.render import run

from . import fixed, generate

if __name__ == "__main__":
    for model in (fixed, generate):
        run(model.ROOT, model.plan)
