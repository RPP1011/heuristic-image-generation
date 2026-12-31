#!/bin/bash
# Offline validation after a fresh checkout of both the experiment and its dependencies.
set -eu
source env.sh
sha256sum -c frozen.txt
sha256sum -c appearance.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
python -m zipfile -e examples.zip "$d"
python draw.py --replay "$d/focus-pivot-12-0.json" --out "$d/replay.png"
cmp "$d/replay.png" "$d/focus-pivot-12-0.png"
python draw.py --case 12 --contact 0 --out "$d/apart.png"
cmp "$d/apart.png" "$d/focus-apart-12-0.png"
python draw.py --case 48 --set fresh --engine wash --out "$d/context.png"
cmp "$d/context.png" "$d/fresh-wash-48-0.png"
python draw.py --case 12 --engine center --out "$d/center.png"
cmp "$d/center.png" "$d/focus-center-12-0.png"
python - <<'PY'
from draw import *
from omit import inspect,summary
effects=read('effects')
summary(effects)
row=read('holdout')[0]
assert inspect(row['text'],row['seeds'][0],'wash')==effects['00-0']
db=model();atlas=Atlas();W=Wardrobe();places=Places()
for g,i in [('focus',24),('natural',0),('fresh',60),('fresh',20)]:
    r=read('holdout' if g=='fresh' else g)[i]
    k=f'{i:02d}-1'
    hashes=read(g+'_hashes')
    if g!='fresh':hashes.update(read('extra/'+g+'_hashes'))
    for m,h in hashes.items():
        if m=='reference':continue
        p,_=program(db,atlas,W,r['text'],r['seeds'][1],m,places)
        raw=encode(render_one(atlas,W,places,p))
        assert sha(raw)==h[k][0],(g,i,m)
for f in ['examples','words','studio','focus','gallery','natural','places','outlines','fabric']:
    with zipfile.ZipFile(f+'.zip') as z:assert z.testzip() is None
PY
cp results.json follow.json "$d"
python follow.py >/dev/null
cmp follow.json "$d/follow.json"
python results.py >/dev/null
cmp results.json "$d/results.json"
python review.py --seed 740330
test -s review.html
echo VERIFIED
