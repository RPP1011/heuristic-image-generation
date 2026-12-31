"""Compare the complete frozen suite and all lessons without choosing renders."""

from claims.report import run

from .studio import MODELS, TITLES

if __name__ == "__main__":
    run(MODELS, TITLES, "Where should the subject end?", ", ".join(TITLES))
