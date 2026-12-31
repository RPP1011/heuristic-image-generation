#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
python -m zipfile -e logs.zip .
d=$(mktemp -d)
cp results.json compare.json isolated.json review.json follow.json "$d/"
python results.py
python compare.py
python isolate.py report
python panel.py --report
python follow.py
for f in results compare isolated review follow;do cmp "$f.json" "$d/$f.json";done
python -m zipfile -e kit.zip "$d"
cmp inlay.zip "$d/inlay.zip"
cmp draw.py "$d/draw.py"
cmp pieces.py "$d/pieces.py"
(
 cd "$d"
 unset PYTHONPATH
 python draw.py whale --method cross --seed 41 --out before.png >before.txt
 python draw.py --replay before.json --out same.png >same.txt
 cmp same.png before.png
 python draw.py --replay before.json --part 0 --color e51010 --shape 21 --move 3 -2 --out after.png >after.txt
 python - <<'PY'
import json
from pathlib import Path
a,b=[json.loads(Path(f+'.json').read_text()) for f in ('before','after')]
assert a['pieces'][1:]==b['pieces'][1:]
assert b['pieces'][0][4:]==[16,16,229,21]
assert Path('after.png').read_bytes()!=Path('before.png').read_bytes()
PY
)
python - <<'PY'
from inlay import Inlay,METHODS
from route import Route
from plan import read,sha
from stream import encode
import sys
for m in METHODS:
    e=Inlay(m)
    n=0
    for g in ('natural','fresh'):
        ps=read('holdout' if g=='fresh' else g)
        rows=read(g+'_'+m)
        for i in (0,12,len(ps)//2,len(ps)-1):
            for j,seed in enumerate(ps[i]['seeds']):
                p=e.plan(ps[i]['text'],seed)
                assert sha(encode(e.render(p)))==rows[f'{i:02d}-{j}']['sha'],(m,g,i,j)
                n+=1
    print(m,n,'exact',flush=True)
for m in ('glaze','align','reflow','pair'):
    e=Inlay(m) if m in METHODS else Route(m)
    rows=read('confirm_rows')[m]
    for i in (1,8,22,31):
        t=read('confirm')[i]
        for j,seed in enumerate(t['seeds']):
            p=e.plan(t['text'],seed)
            assert sha(encode(e.render(p)))==rows[f'{i:02d}-{j}']['sha'],(m,i,j)
    print(m,8,'confirmation exact',flush=True)
assert not any(m in sys.modules for m in ('sklearn','torch','diffusers','open_clip'))
PY
python scene.py --method pair --group confirm --case 8 --out "$d/test.png"
python scene.py --method inlay --case 12 --out "$d/bee.png"
echo CHECKED
