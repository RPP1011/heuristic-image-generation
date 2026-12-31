#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u paired.py cut
python -u paired.py solo
echo TIMED
cd solo
../gpu/bin/python -u ../judge.py clip fresh
../gpu/bin/python -u ../judge.py detect fresh
../gpu/bin/python -u ../reuse.py
echo SUCCESS
