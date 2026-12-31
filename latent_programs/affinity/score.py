"""Run the unchanged polygon evaluator after all predictions are frozen."""

from contours.score import main

from .data import OUT

if __name__ == "__main__":
    main(OUT)
