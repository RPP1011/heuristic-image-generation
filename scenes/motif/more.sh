#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u more.py
cd more
../gpu/bin/python -u ../judge.py clip fresh
../gpu/bin/python -u ../judge.py detect fresh
../gpu/bin/python -u ../reuse.py
echo SUCCESS
