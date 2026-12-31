"""Test the shared editor on this study's scene programs."""

from quality.check_browser import main

from .focus import plan as alternate
from .generate import plan
from .inspect import FOLDER

if __name__ == "__main__":
    main(plan, FOLDER, alternate)
