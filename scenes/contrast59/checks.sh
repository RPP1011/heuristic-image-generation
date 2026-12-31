#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
python -m zipfile -e examples.zip "$d"
python draw.py --replay "$d/focus-whole-00-0.json" --out "$d/replay.png"
cmp "$d/replay.png" "$d/focus-whole-00-0.png"
python draw.py --replay "$d/replay.json" --layer 0 --tone blue --out "$d/change.png"
python draw.py --case 0 --engine single --out "$d/single.png"
cmp "$d/single.png" "$d/focus-single-00-0.png"
python - "$d/change.png" <<'PY'
import sys,cv2 as cv
import numpy as np
from pathlib import Path
a,b=[cv.imread(str(Path(sys.argv[1]).with_name(f))) for f in ('replay.png','change.png')]
assert np.array_equal(a[:,512:],b[:,512:]) and not np.array_equal(a,b)
from wide import *
from mathops import encode
import zipfile
for m in ENGINES+['matched']:
    engine=Wide(m)
    for g,i in [('focus',21),('natural',7),('fresh',0),('fresh',48)]:
        r=read('holdout' if g=='fresh' else g)[i]
        p,pic=engine.plan(r['text'],r['seeds'][1])
        assert sha(encode(engine.render(p,pic)))==read(g+'_hashes')[m][f'{i:02d}-1'][0]
for f in ['examples','focus','gallery','natural','regions','atlas','motif','fabric','outlines']:
    with zipfile.ZipFile(f+'.zip') as z:assert z.testzip() is None
PY
cp results.json surface.json matched.json "$d/"
python wide.py
cmp matched.json "$d/matched.json"
python results.py >/dev/null
cmp results.json "$d/results.json"
python surface.py
cmp surface.json "$d/surface.json"
python review.py --seed 60521
test -s review.html
echo VERIFIED