#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
python -u source.py 12 | tee spatial_fetch.log
python -u fit_layout.py check | tee checklayout.log
python -u layout.py fit check train | tee extract.log
bash pipeline.sh
python -u reduced.py | tee reduced.log
python -u compare_reduced.py --validate | tee reduced_eval.log
python audit_layout.py
