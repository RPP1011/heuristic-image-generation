"""Export all 520 materialized states using the shared offline inspector."""

from pathlib import Path

from quality.inspect import export

from .generate import plan

FOLDER = Path("cache/contours")

if __name__ == "__main__":
    export(plan, FOLDER)
