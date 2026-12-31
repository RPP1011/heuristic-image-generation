#!/bin/bash
set -eu
export PYTHONPATH="$PWD/../splice55:$PWD/../motif"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for f in anno.zip cache selected.json;do ln -sfn ../motif/$f $f;done
python -u extract.py "$@"
python -u name.py
echo NAMED
