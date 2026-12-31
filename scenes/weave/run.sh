#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u series.py weave 1
for m in bag small guide retrieval relay; do
    python -u series.py "$m" 4
done
python -u series.py join
echo RENDERED
gpu/bin/python -u judge.py clip fresh
gpu/bin/python -u judge.py detect fresh
echo SUCCESS
