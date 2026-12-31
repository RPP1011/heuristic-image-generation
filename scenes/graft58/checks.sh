#!/bin/bash
# Offline conformance tests in an ordinary checkout.
set -eu
source env.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
python -m zipfile -e examples.zip "$d"
python draw.py --replay "$d/focus-named-00-0.json" --out "$d/replay.png"
cmp "$d/replay.png" "$d/focus-named-00-0.png"
python draw.py --replay "$d/focus-named-00-0.json" --layer 0 --tone blue --out "$d/change.png"
python draw.py --engine local --case 0 --out "$d/red.png"
python draw.py --replay "$d/red.json" --layer 0 --tone blue --out "$d/edit.png"
python draw.py --engine local --case 1 --out "$d/blue.png"
cmp "$d/edit.png" "$d/blue.png"
python - "$d/change.png" <<'PY'
import sys,cv2 as cv
import numpy as np
from pathlib import Path
a,b=[cv.imread(str(Path(sys.argv[1]).with_name(f))) for f in ('focus-named-00-0.png','change.png')]
assert np.array_equal(a[:,512:],b[:,512:]) and not np.array_equal(a,b)
PY
python draw.py --engine blind --set natural --case 0 --out "$d/blind.png"
cmp "$d/blind.png" "$d/natural-blind-00-0.png"
python - <<'PY'
from graft import *
from mathops import encode
import zipfile
for m in ENGINES:
    engine=Engine(m)
    for g,i in [('focus',21),('natural',7),('fresh',0),('fresh',48)]:
        r=read('holdout' if g=='fresh' else g)[i]
        p,pic=engine.plan(r['text'],r['seeds'][1])
        assert sha(encode(engine.render(p,pic)))==read(g+'_hashes')[m][f'{i:02d}-1'][0]
for f in ['examples','studio','focus','gallery','natural','regions','atlas','motif','fabric','outlines']:
    with zipfile.ZipFile(f+'.zip') as z:assert z.testzip() is None
PY
cp results.json audit.json comparison.json "$d/"
python compare.py >/dev/null
cmp comparison.json "$d/comparison.json"
python results.py >/dev/null
cmp results.json "$d/results.json"
python audit.py >/dev/null
cmp audit.json "$d/audit.json"
python review.py --seed 60521
test -s review.html
echo VERIFIED
