from distinctive.audit import run

from . import generate
from .fit import view

if __name__ == "__main__":
    run(generate, observer=view)
