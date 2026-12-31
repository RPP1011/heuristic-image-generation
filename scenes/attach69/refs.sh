#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gpu/bin/python -u ../motif/reference.py --natural
gpu/bin/python -u ../motif/reference.py
until test -s focus.json;do sleep 2;done
gpu/bin/python -u ../motif/reference.py --focus
echo REFERENCE