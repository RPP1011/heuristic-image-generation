#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python -u fit_layout.py | tee solve_layout.log
python -u layout.py val | tee val_layout.log
python -u predict.py --cache | tee cache.log
python -u predict.py --validate | tee score_layout.log
