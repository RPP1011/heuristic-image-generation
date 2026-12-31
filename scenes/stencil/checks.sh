#!/bin/bash
# Offline validation after a fresh checkout of both the experiment and its dependencies.
set -eu
source env.sh
sha256sum -c frozen.txt
sha256sum -c appearance.txt
sha256sum -c context.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
python -m zipfile -e examples.zip "$d"
python draw.py --replay "$d/focus-stencil-12-0.json" --out "$d/replay.png"
cmp "$d/replay.png" "$d/focus-stencil-12-0.png"
python draw.py --case 12 --contact 0 --out "$d/apart.png"
cmp "$d/apart.png" "$d/focus-apart-12-0.png"
python draw.py --case 48 --set fresh --engine context --out "$d/context.png"
cmp "$d/context.png" "$d/fresh-context-48-0.png"
python draw.py --case 0 --set natural --engine combined --out "$d/extra.png"
python - "$d/extra.png" <<'PY'
from draw import *
import sys
assert sha(Path(sys.argv[1]).read_bytes())==read('extra/natural_hashes')['combined']['00-0'][0]
db=model();atlas=Atlas();W=Wardrobe();places=Places()
for g,i in [('focus',24),('natural',0),('fresh',60),('fresh',20)]:
    r=read('holdout' if g=='fresh' else g)[i]
    k=f'{i:02d}-1'
    for m,h in read(g+'_hashes').items():
        if m in ('reference','bare'):continue
        p=build(db,atlas,W,r['text'],r['seeds'][1],m)
        raw=encode(render_one(atlas,W,places,p))
        assert sha(raw)==h[k][0],(g,i,m)
for f in ['examples','studio','focus','gallery','natural','places','outlines','fabric']:
    with zipfile.ZipFile(f+'.zip') as z:assert z.testzip() is None
PY
cp results.json cross.json "$d"
python cross.py >/dev/null
cmp cross.json "$d/cross.json"
python results.py >/dev/null
cmp results.json "$d/results.json"
python review.py --seed 740330
test -s review.html
echo VERIFIED
