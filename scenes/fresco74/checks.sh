#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
cp results.json compare.json "$d/"
python results.py
python compare.py
for f in results compare;do cmp "$f.json" "$d/$f.json";done
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --replay natural-00.json --out plain.png
 cmp natural-00.png plain.png
 mkdir standalone
 cp *.paint paint.py standalone/
 cd standalone
 for f in *.paint;do
   python paint.py "$f" --out result.png
   cmp "../${f%.paint}.png" result.png
 done
 python paint.py natural-00.paint --levels 2 --out coarse.png
 if cmp -s result.png coarse.png;then exit 1;fi
)
for f in atlas regions fields poses vectors strokes parts;do ln -s "$PWD/$f.zip" "$d/$f.zip";done
python - <<'PY'
from draw import *
import sys
for m in ARMS:
    e=Fresco(m)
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
 python draw.py --replay natural-00.json --layer 0 --surface mean --share 0.25 --out shift.png
 python draw.py --replay natural-00.json --restore-layout --out restored.png
 python draw.py --replay natural-00.json --method joint --out base.png
 python draw.py 'A cat near a dog' --seed 27 --out pets.png
 python - <<'PY'
from draw import *
e=Fresco('fresco')
for f in sorted(Path().glob('*-??.json')):
    p=json.loads(f.read_text())
    assert encode(replay(p))==f.with_suffix('.png').read_bytes()
    i=int(f.stem.split('-')[1])
    q=read('holdout' if f.stem.startswith('fresh') else 'natural')[i]
    assert encode(e.render(e.plan(q['text'],q['seeds'][0])))==f.with_suffix('.png').read_bytes()
    print(f,'EXACT')
a=read('natural-00'); b=read('shift')
assert a['sha256']!=b['sha256'] and a['layers'][1:]==b['layers'][1:]
assert a.get('field')==b.get('field')
c=read('restored')
assert a['layers'][0]['alpha71']==b['layers'][0]['alpha71']
assert c['framing']['restored'] and c['sha256']!=a['sha256'] if a['framing']['candidate'] else c['sha256']==a['sha256']
assert read('pets')['layers'][0]['fusion']['rule']=='alloy'
PY
)
python - "$d" <<'PY'
import sys
from pathlib import Path
from plan import read,sha
assert sha((Path(sys.argv[1])/'base.png').read_bytes())==read('natural_joint')['00-0']['sha']
PY
echo CHECKED
