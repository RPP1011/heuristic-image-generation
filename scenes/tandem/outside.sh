#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u outside.py
gpu/bin/python -u reference.py --natural
python outside.py --join
gpu/bin/python judge.py clip natural
gpu/bin/python judge.py detect natural
python analysis.py
echo SUCCESS
