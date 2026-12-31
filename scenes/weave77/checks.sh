#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
python -m zipfile -e logs.zip .
d=$(mktemp -d)
for n in compare results pairs isolation held follow review local difficulty;do cp "$n.json" "$d/";done
python compare.py
python pair.py
python results.py
python isolate.py report
python withhold.py --report
python difficulty.py
python local.py --report
python follow.py
python review.py --report
for n in compare results pairs isolation held follow review local difficulty;do cmp "$d/$n.json" "$n.json";done
python -m zipfile -e kit.zip "$d/kit"
cmp weave.py "$d/kit/weave.py"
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
 python draw.py --replay natural-02.json --layer 0 --axis 0 1.5 --mode pool --out edit.png
 python - <<'PY'
import json
from pathlib import Path
a,b=[json.loads(Path(n+'.json').read_text()) for n in ['natural-02','edit']]
assert b['layers'][0]['quilt']['coeff'][0]==1.5
assert a['sha256']!=b['sha256'] and a['layers'][1:]==b['layers'][1:]
PY
)
python - <<'PY'
from phase import Phase
from weave import engine,METHODS
from plan import read,sha
from stream import encode
import sys
for m in METHODS+['phase']:
    e=Phase() if m=='phase' else engine(m)
    n=0
    for g in ('natural','fresh'):
        ps=read('holdout' if g=='fresh' else g)
        rows=read('phase_'+g if m=='phase' else g+'_'+m)
        for i in (2,11,len(ps)//2,len(ps)-1):
            for j,seed in enumerate(ps[i]['seeds']):
                p=e.plan(ps[i]['text'],seed)
                assert sha(encode(e.render(p)))==rows[f'{i:02d}-{j}']['sha'],(m,g,i,j)
                n+=1
    print(m,n,'exact',flush=True)
assert not any(m in sys.modules for m in ('sklearn','torch','diffusers','open_clip'))
PY
echo CHECKED
