#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
cp results.json support.json compare.json "$d/"
python results.py
python support.py --summary
python compare.py
for f in results support compare;do cmp "$f.json" "$d/$f.json";done
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
for f in fields poses vectors strokes parts;do ln -s "$PWD/$f.zip" "$d/$f.zip";done
python - <<'PY'
from draw import *
import sys
for m in ARMS:
    e=Lexicon(m)
    n=0
    for g in ('natural','fresh','focus'):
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
 python draw.py --replay focus-28.json --layer 0 --tone blue --out shift.png
 python draw.py 'A poodle beside a fireplug' --seed 27 --out pets.png
 python - <<'PY'
from draw import *
e=Lexicon()
for f in sorted(Path().glob('*-??.json')):
    p=json.loads(f.read_text())
    assert encode(replay(p))==f.with_suffix('.png').read_bytes()
    i=int(f.stem.split('-')[1])
    q=read('holdout' if f.stem.startswith('fresh') else f.stem.split('-')[0])[i]
    assert encode(e.render(e.plan(q['text'],q['seeds'][0])))==f.with_suffix('.png').read_bytes()
    print(f,'EXACT')
a=read('focus-28'); b=read('shift')
assert a['sha256']!=b['sha256'] and a['layers'][1:]==b['layers'][1:]
assert a.get('field')==b.get('field')
assert {l['kind'] for l in read('pets')['layers']}=={'dog','fire hydrant'}
PY
)
echo CHECKED
