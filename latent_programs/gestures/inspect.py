"""Export every scene to a standalone region editor."""

from pathlib import Path

from affinity.inspect import build

from .generate import plan

FOLDER = Path("cache/gestures")

if __name__ == "__main__":
    build(plan, FOLDER)
