#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p confirm
cd confirm
ln -sfn ../confirm.json natural.json
ln -sfn ../sprint-weight sprint-weight
../gpu/bin/python -u ../../motif/reference.py --natural
echo CONFIRMED
