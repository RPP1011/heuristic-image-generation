#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p plates
cp motif.py scenery.py mathops.py plan.py press.py plates.py motif.zip press.zip holdout.json plates/
cd plates
python -u plates.py press
python -u plates.py ink &
p=$!
python -u plates.py rigid
wait "$p"
cd ..
cp -r plates/fresh/* fresh/
cp plates/{press,ink,rigid}_{time,hashes}.json plates/plates.json .
echo SUCCESS
