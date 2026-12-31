"""Compare every generated scene at the frozen seeds."""

from extent.report import main

from .studio import MODELS

if __name__ == "__main__":
    main(MODELS, ["Previous", "New matches", "Also fit materials"], "Matching parts")
