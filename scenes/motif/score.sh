#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python join.py
gpu/bin/python -u judge.py clip fresh
gpu/bin/python -u judge.py detect fresh
gpu/bin/python -u reuse.py
echo SUCCESS
