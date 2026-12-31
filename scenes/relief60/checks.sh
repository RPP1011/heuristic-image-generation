#!/bin/bash
# Verify the published fits and summaries without downloading data or weights.
set -eu
source env.sh
sed 's/  trial.py$/  original_trial.py/' frozen.txt | sha256sum -c -
sha256sum -c addition.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
cp results.json "$d/"
python results.py
cmp results.json "$d/results.json"
python -m zipfile -e examples.zip "$d"
python - <<'PY'
from draw import *
from etch import Etcher
import sys
for f in ['vectors','strokes','fresh','focus','natural','examples']:
    with zipfile.ZipFile(f+'.zip') as z:assert z.testzip() is None
for m in METHODS+('etch',):
    E=Etcher() if m=='etch' else Engine(m)
    for group,i in [('focus',0),('fresh',0),('natural',0),('focus',36)]:
        q=read('holdout' if group=='fresh' else group)[i]
        p=E.plan(q['text'],q['seeds'][0])
        assert not any(n in sys.modules for n in ['torch','open_clip','diffusers'])
        pic=E.render(p)
        h=sha(encode(pic))
        assert h==sha(encode(replay(embed(E,p))))
        old=read(group+'_'+m)[f'{i:02d}-0']['sha']
        if h!=old:print('Cross-host PNG difference',m,group,i)
print('PROGRAMS')
PY
python draw.py --method etch --case 0 --out "$d/ink.png"
cp draw.py relief.py etch.py "$d/"
(
    cd "$d"
    python draw.py --replay ink.json --out copy.png
    cmp ink.png copy.png
    python draw.py --replay ink.json --layer 0 --ink 0 --out edit.png
    python draw.py --replay focus-00.json --layer 0 --tone blue --out blue.png
    python - <<'PY'
import cv2 as cv,numpy as np
a,b=[cv.imread(p+'.png') for p in ['ink','edit']]
assert not np.array_equal(a,b) and np.array_equal(a[:,512:],b[:,512:])
PY
)
echo VERIFIED