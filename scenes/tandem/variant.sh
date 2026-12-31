#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd extra
for g in focus natural;do
    ../gpu/bin/python ../judge.py clip "$g"
    ../gpu/bin/python ../judge.py detect "$g"
done
../gpu/bin/python -u ../proximity.py
cd ..
python -u contrast.py
echo SUCCESS
