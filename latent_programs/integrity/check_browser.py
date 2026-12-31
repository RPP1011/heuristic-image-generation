from contrastive.check_browser import main

from .data import CACHE
from .shape import MODELS, plan
from .studio import build

if __name__ == "__main__":
    main(MODELS, plan, CACHE, build)
