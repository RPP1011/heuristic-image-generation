#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python costume.py
python words.py
gpu/bin/python judge.py clip words
gpu/bin/python judge.py detect words
python contrast.py
echo SUCCESS
