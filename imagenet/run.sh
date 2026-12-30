#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python -u source.py 12 | tee fetch.log
python -u photos.py | tee sample.log
python -u features.py fit | tee fit.log
python -u observe.py mid train | tee observe.log
bash solve.sh
python check.py
python analyze.py
python -u density.py | tee density.log
python -u denseval.py | tee denseval.log
python -u jitter.py | tee jitter.log
python -u jitterval.py | tee jitterval.log
python views.py
