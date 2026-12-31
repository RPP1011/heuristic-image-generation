#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
gpu/bin/python -u ../motif/reference.py --focus
gpu/bin/python -u ../motif/reference.py --natural
echo SUBSETS
gpu/bin/python -u ../motif/reference.py
echo REFERENCE
