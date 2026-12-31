from claims.report import run

from .studio import MODELS, TITLES

if __name__ == "__main__":
    run(
        MODELS,
        TITLES,
        "Can pointed examples change the pose?",
        ", ".join(TITLES),
        start=2,
    )
