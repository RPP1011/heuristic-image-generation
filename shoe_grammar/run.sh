#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -f masks.npz ]]; then
    python ../shoe_generator/fetch.py
    python data.py
fi
g++ -O3 -fPIC -std=c++17 -shared encode.cpp -o encode.so
python test_codec.py
python disks.py
python grammar.py &
main=$!
python control.py &
null=$!
wait "$main"
wait "$null"
python evaluate.py
python gallery.py
python probe.py
python replicate.py
python generate.py
python atlas.py
python families.py
python compare.py
