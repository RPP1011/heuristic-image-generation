#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
cp results.json compare.json "$d/"
python results.py
python compare.py
for f in results compare;do cmp "$f.json" "$d/$f.json";done
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
(cd "$d";unset PYTHONPATH;python draw.py --replay natural-06.json --out plain.png;cmp natural-06.png plain.png)
for f in patterns fields poses vectors strokes parts;do ln -s "$PWD/$f.zip" "$d/$f.zip";done
python - <<'PY'
from draw import *
import sys
for m in ARMS:
    if m=='photo' and not Path('atlas.zip').exists():continue
    e=Marks(m)
    n=0
    for g in ('natural','fresh'):
        ps=read('holdout' if g=='fresh' else g)
        rows=read(g+'_'+m)
        for i in (0,len(ps)//2,len(ps)-1):
            for j,seed in enumerate(ps[i]['seeds']):
                p=e.plan(ps[i]['text'],seed)
                assert sha(encode(e.render(p)))==rows[f'{i:02d}-{j}']['sha']
                n+=1
    print(m,n,'exact')
assert not any(m in sys.modules for m in ('torch','diffusers','open_clip'))
PY
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --replay natural-06.json --layer 0 --coarse 0 --fine 0 --out shift.png
 python draw.py --replay natural-06.json --stamp 0 6 6 12 96 --out stamp.png
 python draw.py 'A cat near a dog' --seed 27 --out pets.png
 python - <<'PY'
from draw import *
e=Marks('sample')
for f in sorted(Path().glob('*-??.json')):
    p=json.loads(f.read_text())
    assert encode(replay(p))==f.with_suffix('.png').read_bytes()
    i=int(f.stem.split('-')[1])
    q=read('holdout' if f.stem.startswith('fresh') else 'natural')[i]
    assert encode(e.render(e.plan(q['text'],q['seeds'][0])))==f.with_suffix('.png').read_bytes()
    print(f,'EXACT')
a=read('natural-06'); b=read('shift')
assert a['sha256']!=b['sha256'] and a['layers'][1:]==b['layers'][1:]
assert a.get('field')==b.get('field')
c=read('stamp')
assert a['layers'][0]['alpha70']==c['layers'][0]['alpha70']
assert list(unpack(c['layers'][0]['marks']['levels'][0]['codes']).reshape(12,12,2)[6,6])==[12,96]
assert a['sha256']!=c['sha256']
assert read('pets')['layers'][0]['marks']['levels']
PY
)
echo CHECKED
