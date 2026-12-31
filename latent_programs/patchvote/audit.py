"""Compare each experimental subject with its original and registered inputs."""

from claims.fit import observe
from consensus.audit import run

from .shape import MODELS

if __name__ == "__main__":
    for model in MODELS[2:]:
        run(model, observe=observe)
