#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
cp results.json audit.json "$d/"
python results.py
cmp results.json "$d/results.json"
python audit.py
cmp audit.json "$d/audit.json"
python - <<'PY'
from draw import *
import sys
for name in ('parts','examples','studio','kit','fresh','focus','vectors','strokes'):
    with zipfile.ZipFile(name+'.zip') as z:assert z.testzip() is None
different=0
baseline={}
for m in ARMS:
    e=Stream(m)
    for group,i in [('focus',0),('focus',6),('fresh',0),('fresh',52)]:
        row=read('holdout' if group=='fresh' else group)[i]
        p=e.plan(row['text'],row['seeds'][0])
        digest=sha(encode(e.render(p)))
        baseline[m,group,i]=digest
        assert digest==sha(encode(replay(embed(e,p))))
        if digest!=read(group+'_'+m)[f'{i:02d}-0']['sha']:different+=1
        if m in ('stream','guided'):
            for l in p['layers']:l['strength']=0.
            control='donor' if m=='stream' else 'selected'
            assert sha(encode(replay(p)))==baseline[control,group,i]
assert not any(name in sys.modules for name in ['torch','diffusers','open_clip'])
print('Cross-host PNG differences',different,'of 36')
PY
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
(
    cd "$d"
    unset PYTHONPATH
    python draw.py --replay guided-focus-00.json --out replay.png
    python draw.py --replay guided-focus-00.json --layer 0 --strength 0 --out change.png
    python - <<'PY'
import cv2 as cv,numpy as np
a,b=[cv.imread(f+'.png') for f in ('replay','change')]
assert np.array_equal(a[:,512:],b[:,512:]) and not np.array_equal(a,b)
PY
)
cp -L vectors.zip strokes.zip parts.zip "$d/"
(
    cd "$d"
    unset PYTHONPATH
    python draw.py --case 0 --method guided --out kit.png
    cmp kit.png replay.png
)
echo VERIFIED