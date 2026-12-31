"""Every frozen prompt for both new generators."""

from distinctive.report import main

from .studio import MODELS, TITLES

if __name__ == "__main__":
    main(MODELS, TITLES, "Competing terms")
