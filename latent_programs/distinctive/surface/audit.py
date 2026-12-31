"""Compare both local materials to their independent measurements."""

from distinctive.audit import run

from . import fixed, generate

if __name__ == "__main__":
    for model in [fixed, generate]:
        run(model)
