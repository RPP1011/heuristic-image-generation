#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
reports="results compare coverage held isolation"
if [ -s followup.zip ];then reports="$reports empirical_summary";python -m zipfile -e followup.zip .;fi
for f in $reports;do cp "$f.json" "$d/";done
python -m zipfile -e logs.zip .
python results.py
python compare.py
python coverage.py
python withhold.py --report
python isolate.py report
if [ -s followup.zip ];then python analyze.py;fi
for f in $reports;do cmp "$f.json" "$d/$f.json";done
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
(
 cd "$d";unset PYTHONPATH
 python draw.py --replay natural-08.json --out plain.png
 cmp natural-08.png plain.png
 python draw.py --replay natural-08.json --axis 1 -1.5 --out edit.png
 python draw.py --replay natural-08.json --axis 1 -1.5 --channel color --out hue.png
)
for f in trees poses fields;do ln -s "$PWD/$f.zip" "$d/$f.zip";done
(
 cd "$d";unset PYTHONPATH
 python draw.py "A cat near a dog" --seed 27 --out pets.png
 python - <<'PY'
from draw import *
import sys
for z in ['vectors','strokes','parts','atlas','regions']:assert not Path(z+'.zip').exists()
e=Tessera()
for f in sorted(Path().glob('*-??.json')):
    p=json.loads(f.read_text())
    assert encode(replay(p))==f.with_suffix('.png').read_bytes()
    assert not any(k in p for k in ['assets','strokes','parts','photos'])
    q=read('holdout' if f.stem.startswith('fresh') else 'natural')[int(f.stem.split('-')[1])]
    assert encode(e.render(e.plan(q['text'],q['seeds'][0])))==f.with_suffix('.png').read_bytes()
    print(f,'EXACT')
a,b,c=map(read,['natural-08','edit','hue'])
assert len({r['sha256'] for r in (a,b,c)})==3
assert a['layers'][1:]==b['layers'][1:]==c['layers'][1:]
assert a['layers'][0]['alpha71']==c['layers'][0]['alpha71']
assert a['layers'][0]['alpha71']!=b['layers'][0]['alpha71']
assert not any(m in sys.modules for m in ('torch','diffusers','open_clip'))
PY
)
python - <<'PY'
from tessera import engine,METHODS
from plan import read,sha
from stream import encode
from coupling import Coupled
from pathlib import Path
for m in METHODS+(['independent','coupled'] if Path('followup.zip').exists() else []):
    e=engine(m) if m in METHODS else Coupled(m)
    n=0
    for g in ('natural','fresh'):
        ps=read('holdout' if g=='fresh' else g)
        h=read(('' if m in METHODS else 'empirical/')+g+'_hashes')[m]
        for i in (0,len(ps)//2,len(ps)-1):
            for j,seed in enumerate(ps[i]['seeds']):
                p=e.plan(ps[i]['text'],seed)
                assert sha(encode(e.render(p)))==h[f'{i:02d}-{j}'][0]
                n+=1
    print(m,n,'exact',flush=True)
PY
echo CHECKED
