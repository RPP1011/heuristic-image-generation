#!/bin/bash
set -eu
source env.sh
bash assets.sh
python -m compileall -q ./*.py
d=$(mktemp -d)
for n in pairs position depth depth_rows quality results supplement novelty compare;do cp "$n.json" "$d/";done
python -m zipfile -e logs.zip .
python compare.py
python pair.py
python position.py --report
python results.py
python depth.py
python supplement.py report
python quality.py --report
python novelty.py --report
for n in pairs position depth depth_rows quality results supplement novelty compare;do cmp "$d/$n.json" "$n.json";done
python -m zipfile -e kit.zip "$d/kit"
for f in draw.py paint.py arrange.py plan.py back.py parse.py neighbors.py fit.py;do cmp "$f" "$d/kit/$f";done
(
 cd "$d/kit";unset PYTHONPATH
 python - <<'PY'
from draw import *
import sys
files=list(Path().glob('*.json'))
assert len(files)==12
for f in files:
    p=json.loads(f.read_text())
    assert sha(encode(render(p)))==p['sha']
    print(f,'exact')
assert not any(m in sys.modules for m in ['torch','diffusers','open_clip','sklearn'])
PY
 python draw.py --replay rider.json --method separate --out separate.png
 python draw.py --replay focus-00.json --layer 0 --place .68 .62 .57 --front --out change.png
 python draw.py --replay focus-00.json --layer 1 --toggle --out hidden.png
 python draw.py --replay hidden.json --layer 1 --toggle --out restored.png
 python - <<'PY'
from plan import read
r=read('focus-00')
assert r['sha']==read('restored')['sha']!=read('hidden')['sha']
assert read('change')['sha']!=r['sha']
assert read('change')['layers'][1]==r['layers'][1]
assert read('rider')['sha']!=read('separate')['sha']
PY
)
python - <<'PY'
import sys
from trial import *
from manifest import METHODS
for g in ('focus','natural','fresh'):
    ps=read('holdout' if g=='fresh' else g)
    h=read(g+'_hashes')
    for m in METHODS[:-1]:
        for i in [0,5,len(ps)//2,len(ps)-1]:
            for j,seed in enumerate(ps[i]['seeds']):
                p=draw(ps[i]['text'],seed,m)
                assert sha(encode(render(p)))==h[m][f'{i:02d}-{j}'][0]
        print(g,m,'exact',flush=True)
assert not any(m in sys.modules for m in ['torch','diffusers','open_clip','sklearn'])
PY
echo CHECKED
