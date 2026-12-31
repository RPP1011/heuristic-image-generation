"""Check the offline editor in the browser and in Python."""

from affinity.check_browser import check_regions
from quality.check_browser import main

from .generate import plan
from .inspect import FOLDER

if __name__ == "__main__":
    check_regions(plan, FOLDER)
    main(plan, FOLDER)
