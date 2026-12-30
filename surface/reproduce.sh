#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Run in surface/ in a fresh checkout. Rebuild only the two shared data caches.
python ../shoe_generator/fetch.py
if [[ ! -f ../shoe_grammar/masks.npz || ! -f ../shoe_grammar/disks.npy ]]; then
    here="$PWD"
    (cd ../shoe_grammar
     if [[ ! -f ut-zap50k-images.zip ]]; then ln -s "$here/ut-zap50k-images.zip" .; fi
     python data.py
     g++ -O3 -fPIC -shared -std=c++17 encode.cpp -o encode.so
     python disks.py)
fi
python collect.py
python - <<'PY'
import numpy as np
a=np.load('real.npz')
b=np.load('../shoe_grammar/masks.npz')
assert np.array_equal(np.packbits(a['mask'],axis=2),b['bits'])
assert np.array_equal(a['split'],b['split'])
PY
python contour.py
python sample.py
python paint.py
python recolor.py
python judge.py --symmetric
python judge.py
python assets.py
python build.py
python check.py
