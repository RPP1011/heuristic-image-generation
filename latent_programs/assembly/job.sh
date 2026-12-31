#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
python -m pip install -q --disable-pip-version-check -r assembly/requirements.txt
python -u -m assembly.fit
