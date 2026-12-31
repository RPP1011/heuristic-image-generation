#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
reports="results compare contact_summary external trade"
for f in $reports;do cp "$f.json" "$d/";done
python -m zipfile -e logs.zip .
python -m zipfile -e balanced.zip balanced
python results.py
python compare.py
python contact_eval.py --report
python external.py
python trade.py
for f in $reports;do cmp "$f.json" "$d/$f.json";done
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --replay natural-02.json --out plain.png
 cmp natural-02.png plain.png
 python draw.py --replay natural-02.json --attach hand --side 0 --out left.png
 python draw.py --replay natural-02.json --attach hand --side 1 --out right.png
 python draw.py --replay natural-24.json --attach none --out base.png
 python draw.py --replay natural-24.json --attach foot --reframe --out ride.png
)
for f in atlas regions fields poses vectors strokes parts;do ln -s "$PWD/$f.zip" "$d/$f.zip";done
(
 cd "$d"
 unset PYTHONPATH
 python draw.py "A woman holding a tennis racket" --seed 27 --out racket.png
 python - <<'PY'
from draw import *
import sys
e=Grip()
for f in sorted(Path().glob('natural-??.json')):
    p=json.loads(f.read_text())
    assert encode(replay(p))==f.with_suffix('.png').read_bytes()
    q=read('natural')[int(f.stem.split('-')[1])]
    assert encode(e.render(e.plan(q['text'],q['seeds'][0])))==f.with_suffix('.png').read_bytes()
    print(f,'EXACT')
a,b=read('left'),read('right')
assert a['grip']['side']==0 and b['grip']['side']==1
assert a['sha256']!=b['sha256']
i=a['grip']['object']
assert a['layers'][i]['alpha71']==b['layers'][i]['alpha71']
assert a['layers'][a['grip']['actor']]==b['layers'][b['grip']['actor']]
assert not any(m in sys.modules for m in ('torch','diffusers','open_clip'))
PY
)
python - "$d" <<'PY'
from balance import Balance
from grip import Grip,METHODS
from plan import read,sha
from stream import encode
from pathlib import Path
import sys
for m in METHODS+['balance']:
    e=Balance() if m=='balance' else Grip(m)
    n=0
    for g in ('natural','fresh'):
        ps=read('holdout' if g=='fresh' else g)
        h=read(('balanced/' if m=='balance' else '')+g+'_hashes')[m]
        for i in (0,len(ps)//2,len(ps)-1):
            for j,seed in enumerate(ps[i]['seeds']):
                p=e.plan(ps[i]['text'],seed)
                assert sha(encode(e.render(p)))==h[f'{i:02d}-{j}'][0]
                n+=1
    print(m,n,'exact',flush=True)
for f,m in [('base','joint'),('ride','framed')]:
    assert sha((Path(sys.argv[1])/(f+'.png')).read_bytes())==read('natural_'+m)['24-0']['sha']
PY
echo CHECKED
