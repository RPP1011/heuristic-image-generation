#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -q --disable-pip-version-check -r assembly/requirements.txt
python -u -m assembly.distance_fit
