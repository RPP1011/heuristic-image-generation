"""Use the common offline editor for the entire study."""

from pathlib import Path

from affinity.inspect import build

from .generate import plan

FOLDER = Path("cache/seams")

if __name__ == "__main__":
    build(plan, FOLDER)
