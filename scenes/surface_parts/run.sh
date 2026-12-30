#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
node test_decoder.cjs
python -u batch.py dev coarse coded scramble predict repeat full_coded
