#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python -u learn.py "$@" | tee learn.log
python -u refine.py | tee refine.log
python -u observe.py mid validation | tee valencode.log
python -u classify.py validate | tee validation.log
python -u classify.py replay | tee replay.log
