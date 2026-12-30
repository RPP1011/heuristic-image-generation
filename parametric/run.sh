#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
# Regenerate parses from the current disk list and source dictionary.
python traces.py --refresh
python fit.py
python transfer.py
python motion.py
python shapes.py
python examples.py
python figure.py
python test.py
