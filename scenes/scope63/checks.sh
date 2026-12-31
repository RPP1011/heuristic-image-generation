#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
sha256sum -c fixed.txt
d=$(mktemp -d)
cp results.json confirm_results.json "$d/"
python results.py
python confirm_results.py
cmp results.json "$d/results.json"
cmp confirm_results.json "$d/confirm_results.json"
python - <<'PY'
from draw import *
import sys
for name in ('kit','examples','focus','fresh','contrast','confirm','parts','vectors','strokes'):
    with zipfile.ZipFile(name+'.zip') as z:assert z.testzip() is None
n=0
different=0
for m in ARMS:
    e=Scope(m) if m!='space' else Space()
    for g,i in [('contrast',0),('contrast',32),('contrast',49),('confirm',0),('confirm',20),('fresh',37),('focus',0)]:
        if m=='space' and g in ('fresh','focus'):continue
        q=read('holdout' if g=='fresh' else g)[i]
        seed=q['seeds'][0]
        p=e.plan(q['text'],seed)
        a=encode(e.render(p))
        t=embed(e,p)
        assert a==encode(replay(t))
        if t.get('operator'):
            mix(t,0)
            base=Scope('bound')
            assert encode(replay(t))==encode(base.render(base.plan(q['text'],seed)))
            mix(t,1)
            assert encode(replay(t))==a
        different+=int(sha(a)!=read(g+'_'+m)[f'{i:02d}-0']['sha'])
        n+=1
print(n,'sampled renders and',different,'cross-host PNG differences')
e=Live()
assert not e.plan('a red circle',27)['layers']
assert not e.plan('a yellow sticky note',27)['layers']
q=e.plan('three black cats standing next to two orange cats',27)
assert [(x['kind'],x['tone']) for x in q['layers']]==[('cat','black')]*3+[('cat','orange')]*2
for s in range(4):
    red,blue=[e.plan('A '+c+' cat to the left of a gray chair.',s) for c in ('red','blue')]
    assert [q['donors'] for q in red['layers']]==[q['donors'] for q in blue['layers']]
assert not any(m in sys.modules for m in ('torch','open_clip','diffusers'))
PY
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --replay contrast-32.json --out replay.png
 python draw.py --replay contrast-32.json --mix 0 --out neutral.png
 python draw.py --replay contrast-00.json --tone blue --out blue.png
 python - <<'PY'
import cv2 as cv,numpy as np
x,y=[cv.imread(f+'.png') for f in ('contrast-00','blue')]
assert np.array_equal(x[:,512:],y[:,512:]) and not np.array_equal(x,y)
PY
)
cp -L vectors.zip parts.zip strokes.zip "$d/"
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --group contrast --case 32 --method link --out kit.png
 cmp kit.png replay.png
 python draw.py --group contrast --case 32 --method bound --out kitbase.png
 cmp kitbase.png neutral.png
 python draw.py 'A cat on a bed' --out live.png
)
echo VERIFIED