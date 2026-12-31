#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p reference_run
cd reference_run
ln -sfn ../sprint-weight sprint-weight
ln -sfn ../contrast.json holdout.json
../gpu/bin/python -u ../../motif/reference.py
cp reference.jsonl ../contrast.jsonl
mkdir -p ../contrast
ln -sfn ../reference_run/fresh/reference ../contrast/reference
echo REFERENCE