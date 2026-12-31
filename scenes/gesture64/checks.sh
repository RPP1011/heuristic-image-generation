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
for name in ('kit','examples','poses','natural','fresh','vectors','strokes','parts'):
    with zipfile.ZipFile(name+'.zip') as z:assert z.testzip() is None
count=0;different=0
for m in ARMS:
    e=engine(m)
    for g,i in [('natural',4),('natural',12),('natural',41),('fresh',0),('fresh',59)]:
        row=read('holdout' if g=='fresh' else g)[i]
        p=e.plan(row['text'],row['seeds'][0])
        a=encode(e.render(p))
        assert encode(replay(embed(e,p)))==a
        different+=int(sha(a)!=read(g+'_'+m)[f'{i:02d}-0']['sha'])
        count+=1
print(count,'samples',different,'differences from archived PNGs')
e=Gesture('reach')
hits=0
for i,row in enumerate(read('natural')):
    p=e.plan(row['text'],row['seeds'][0])
    active=[q['figure'] for q in p['layers'] if 'ik' in q.get('figure',{})]
    if not active:continue
    p=embed(e,p)
    old=encode(replay(p))
    for r in active:adjust(r,0.)
    control=Gesture('joint')
    assert encode(replay(p))==encode(control.render(control.plan(row['text'],row['seeds'][0])))
    for r in active:adjust(r,1.)
    assert encode(replay(p))==old
    hits+=1
    if hits==4:break
assert hits==4
assert not any(m in sys.modules for m in ['torch','open_clip','diffusers'])
PY
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --replay natural-04.json --out replay.png
 python draw.py --replay natural-04.json --tip wrist0 370 235 --out edit.png
 python - <<'PY'
import numpy as np,json
from pathlib import Path
def data(f):return json.loads(Path(f+'.json').read_text())
a,b=data('replay'),data('edit')
x,y=[np.array(q['layers'][0]['figure']['xy']) for q in (a,b)]
assert np.array_equal(np.delete(x,[3,5],axis=0),np.delete(y,[3,5],axis=0))
assert np.max(np.abs(x-y))>1
def lengths(x):return np.linalg.norm(np.diff(x[[1,3,5]],axis=0),axis=1)
assert np.max(np.abs(lengths(x)-lengths(y)))<.001
assert a['sha256']!=b['sha256']
PY
)
cp -L poses.zip vectors.zip strokes.zip parts.zip "$d/"
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --case 4 --method bundle --out kit.png
 cmp replay.png kit.png
 python draw.py 'A man on a skateboard' --method aspect --out extra.png
)
echo VERIFIED