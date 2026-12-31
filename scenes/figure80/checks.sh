#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
python -m zipfile -e logs.zip .
python -m zipfile -e factor.zip .
d=$(mktemp -d)
for n in compare results pairs measure review people hold keypoints local errors factor_results;do cp "$n.json" "$d/";done
python compare.py
python pair.py
python results.py
python measure.py
python errors.py
python factor.py report
python people.py
python hold.py --report
python keypoints.py --report
python local.py --report
python review.py --report
for n in compare results pairs measure review people hold keypoints local errors factor_results;do cmp "$d/$n.json" "$n.json";done
python -m zipfile -e kit.zip "$d/kit"
for f in context.py tailor.py drape.py bodyfit.py;do cmp "$f" "$d/kit/$f";done
cmp draw.py "$d/kit/draw.py"
(
 cd "$d/kit";unset PYTHONPATH
 python - <<'PY'
from draw import *
for f in Path().glob('*-??.json'):
    p=json.loads(f.read_text())
    assert sha(encode(replay(p)))==p['sha256']
    print(f,'portable exact')
PY
 python draw.py --replay natural-27.json --layer 0 --place 0.3 0.55 0.4 --out edit.png
 python draw.py --replay natural-27.json --layer 0 --style blend --tip wrist0 720 140 --out tip.png
 python - <<'PY'
import json
from pathlib import Path
a,b=[json.loads(Path(n+'.json').read_text()) for n in ['natural-27','edit']]
p=json.loads(Path('tip.json').read_text())
assert p['sha256']!=a['sha256'] and p['layers'][0]['figure']['style80']=='blend'
assert b['layers'][0]['x']==.3
assert a['sha256']!=b['sha256'] and a['layers'][1:]==b['layers'][1:]
PY
)
python - <<'PY'
from tailor import engine,METHODS
from plan import read,sha
from stream import encode
import sys
for m in METHODS:
    e=engine(m)
    n=0
    for g in ('natural','fresh'):
        ps=read('holdout' if g=='fresh' else g)
        rows=read(g+'_'+m)
        for i in (2,11,len(ps)//2,len(ps)-1):
            for j,seed in enumerate(ps[i]['seeds']):
                p=e.plan(ps[i]['text'],seed)
                assert sha(encode(e.render(p)))==rows[f'{i:02d}-{j}']['sha'],(m,g,i,j)
                n+=1
    print(m,n,'exact',flush=True)
assert not any(m in sys.modules for m in ('sklearn','torch','diffusers','open_clip'))
PY
echo CHECKED
